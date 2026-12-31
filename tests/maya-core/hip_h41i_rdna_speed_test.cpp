// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// hip_h41i_rdna_speed_test.cpp - Live GPU parity, graph-capture, portability,
// and adversarial regression suite for H41i + RDNA/HIP R3 closures:
//   0. Host-side checks: exhaustive IQ2_XXS/IQ3_XXS/IQ3_S LUTs vs mq::books,
//      StepGraphKey mode/src_mask separation (N1.1), multi_gpu_plan Hy4 helper policy (P1.9),
//      Engram cgroup2 mountinfo parser + per-source buffered tracker (P2.3),
//      and Hy4 helper incremental fit pricing (P1.9)
//   1. Hy4.1 RDNA int8 fused experts (#1805) + WMMA head_mm + T=1/16/32 IQ2_XXS/Q6_K isolation (P2.1)
//   2. Hy4.1 RDNA one-pass window WMMA attention (#1806) + split-KV decode & sparse indexed
//   3. Nano (nemochonk) HIP coherent CPU-MoE graph handshake + fused route+quant (F21)
//   4. Nano RDNA register-resident multi-token GDP recurrence
//   5. RDNA/HIP R3 adversarial regressions:
//      - 5a: DS4 wo_a Q6_K independent CPU Q8_1+Q6_K ref, 0-ULP bit-exactness, 2^-122/subnormal/NaN,
//            Ds4WoaCounters (launch_ok + fallbacks), E==0 normalization, short backing & grid-limit throws (P0.1/P1.1/P1.2/P1.3/N2.1)
//      - 5b: Hy4 hc_pre mode 2 real output verification vs mode 1 & CPU ref (with mc1/mc2 finiteness) at T=17,33 + guards (P0.2)
//      - 5c: Hy4 ix_pool wrap/bounds across pos0=0..15 x T=1..8 with poison sentinels, finiteness & CPU ref (P0.3)
//      - 5d: Repeatable Hy4 hc_post_norm 6-width x 8-length sweep (all 4 streams + exact 4096 check) vs CPU scalar-tree ref (P1.4)
//      - 5e: Inkling split, unsplit short-scratch, and T=16 WMMA/PF4 long-prefill attn with observable route counters,
//            F32/F16/FP8 unsplit comparisons, -Inf sink guards, kv_cap boundaries & negative d_pos (P1.6)
//      - 5f: Inkling opcodes 1001, 1002 (odd NE=127, ties, finite+norm check, N1.2 NaN bias/logit, row_bytes=0, alias),
//            1003 (full-vector E=1024/4096/1028 parity, repeated-call d_done reset, overlaps) (P1.7/N1.2/N1.4)
//      - 5g: FITQ non-uniform repacked experts (N0.1), guarded single-field split y2 & V100 scratch (F1.1),
//            4-stream HC combine epilogue (G1.1), negative-dev & overflow reserve_fast/reserve_fitq (G1.2),
//            generation change & failed first-sync quarantine (P1.5), and grouped FITQ max_experts bounds (P1.11)
//      - 5h: NVFP4 tile/epilogue/bounds across T=1..65 + physically padded 5th expert e==NE with valid slot (P1.11/N1.4/N1.5)
//      - 5i: Isolated T=1 IQ2_XXS GU (padded success, Q4_0 x2 overlap, table-entry overlap) & separate direct WMMA
//            capture for T=1,16,32 Q6_K 128x128 head_mm + short backing throws (P2.1/N1.5)
//      - 5j: Real mixed single-group ExpertPool 3-tensor readback (exact identities/tiers/gens) + 2-device Hy4
//            spill/reset_cold 1x oracle with finite componentwise 2x stale-helper discrimination (P0.4/F0.1/N1.5)
//      - 5k: Single mixed group VRAM + RAM + Disk G0.1 regression (Disk-only, VRAM+RAM+Disk, ring eviction, reset_cold)
//      - 5l: Production gpu_model mutation-boundary, quarantine across all gated entries, and real 2-device
//            reset_expert_pool_cold() + fault-injected initial sync & XOR-preserving address swap (P0.4/F0.1/P1.9)

#include "gpu/q4a_ds4.h"
#include "gpu/q4a_ik2.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4g_rdna_h41i.h"
#include "gpu/q4k_fitq_imma_plan.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_fitq_scratch.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "src/backend/backend_abi.h"
#include "src/backend/client.h"
#include "src/backend/mixed.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_model.h"
#include "src/exec/module_backend.h"
#include "src/exec/multi_gpu_plan.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/step_graph.h"
#include "src/loader/modules.h"
#include "src/quant/iq_tables.h"
#include "sycl/q4s_fitq_xmx_plan.h"

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;
int g_skip = 0;

void check(bool ok, const char * msg) {
    if (ok) {
        ++g_pass;
        std::printf("  PASS  %s\n", msg);
    } else {
        ++g_fail;
        std::printf("  FAIL  %s\n", msg);
    }
}

void skip_check(const char * msg) {
    ++g_skip;
    std::printf("  SKIP  %s\n", msg);
}

struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(const std::string & tag) {
        const uint64_t salt = static_cast<uint64_t>(reinterpret_cast<std::uintptr_t>(this)) ^ 0x51a04422ull;
        dir = std::filesystem::temp_directory_path() / (tag + "_" + std::to_string(salt));
        std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
    std::string file(const std::string & name) const { return (dir / name).string(); }
};

struct ScopedEnvVar {
    std::string name;
    bool        had_old = false;
    std::string old_val;
    static void apply_checked(const char * n, const char * v) {
#if defined(_WIN32)
        const int rc = _putenv_s(n, v ? v : "");
        if (rc != 0) throw std::runtime_error(std::string("ScopedEnvVar: _putenv_s failed for ") + n);
#else
        const int rc = v ? setenv(n, v, 1) : unsetenv(n);
        if (rc != 0) throw std::runtime_error(std::string("ScopedEnvVar: env update failed for ") + n);
#endif
        if (v != nullptr) {
            const char * got = std::getenv(n);
            if (!got || std::strcmp(got, v) != 0) {
                throw std::runtime_error(std::string("ScopedEnvVar: env readback mismatch for ") + n);
            }
        }
    }
    ScopedEnvVar(const char * n, const char * v) : name(n) {
        if (const char * prev = std::getenv(n)) {
            had_old = true;
            old_val = prev;
        }
        apply_checked(n, v);
    }
    ~ScopedEnvVar() {
        bool ok = true;
#if defined(_WIN32)
        const int rc = _putenv_s(name.c_str(), had_old ? old_val.c_str() : "");
        if (rc != 0) ok = false;
#else
        const int rc = had_old ? setenv(name.c_str(), old_val.c_str(), 1) : unsetenv(name.c_str());
        if (rc != 0) ok = false;
#endif
        const char * got = std::getenv(name.c_str());
        if (had_old) {
            if (got == nullptr || std::strcmp(got, old_val.c_str()) != 0) ok = false;
        } else {
            if (got != nullptr && got[0] != '\0') ok = false;
        }
        if (!ok) {
            ++g_fail;
            std::printf("  FAIL  ScopedEnvVar restore failed for %s\n", name.c_str());
        }
    }
};

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ull) {}
    uint32_t u32() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return (uint32_t) ((s * 0x2545f4914f6cdd1dull) >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * ((float) (u32() >> 8) * (1.0f / 16777216.0f));
    }
};

uint16_t f32_to_f16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return (uint16_t) (s | 0x7e00u);
    if (a >= 0x477ff000u) return (uint16_t) (s | 0x7c00u);
    if (a < 0x38800000u) {
        const float r = std::fabs(f) * 16777216.0f;
        return (uint16_t) (s | (uint32_t) std::lrintf(r));
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return (uint16_t) (s | (r >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t u = 0;
    if (e == 0u) {
        if (m == 0u) {
            u = s;
        } else {
            float v = std::ldexp((float) m, -24);
            return (h & 0x8000u) ? -v : v;
        }
    } else if (e == 31u) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t round_bias = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) ((u + round_bias) >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float ue4m3_half_to_f32(uint8_t u) {
    const int e = (u >> 3) & 15;
    const int m = u & 7;
    if (e == 0) return std::ldexp((float) m, -10);
    return std::ldexp((float) (8 + m), e - 11);
}

uint8_t f32_to_fp8_e4m3(float x) {
    if (!std::isfinite(x)) return 0x7fu;
    const uint8_t s = (x < 0.0f) ? 0x80u : 0u;
    float a = std::fabs(x);
    if (a > 448.0f) a = 448.0f;
    if (a < std::ldexp(1.0f, -9)) return s;
    int best_c = 0;
    float best_err = 1e30f;
    for (int c = 0; c < 127; ++c) {
        const int e = (c >> 3) & 15;
        const int m = c & 7;
        const float val = (e == 0) ? std::ldexp((float) m, -9) : std::ldexp((float) (8 + m), e - 10);
        const float err = std::fabs(val - a);
        if (err < best_err) { best_err = err; best_c = c; }
    }
    return (uint8_t) (s | (uint8_t) best_c);
}

void quantize_q8_0_row(const float * src, int n_in, uint8_t * dst) {
    const int nb = n_in / 32;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float    d   = amax / 127.0f;
        const float    inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t dh  = f32_to_f16(d);
        uint8_t *      blk = dst + (size_t) b * 34u;
        std::memcpy(blk, &dh, 2);
        for (int i = 0; i < 32; ++i) {
            int q = (int) std::lrintf(src[b * 32 + i] * inv);
            q     = std::max(-127, std::min(127, q));
            blk[2 + i] = (uint8_t) (int8_t) q;
        }
    }
}

void quantize_q4_0_row(const float * src, int n_in, uint8_t * dst) {
    const int nb = n_in / 32;
    for (int b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[b * 32 + i]));
        const float    d   = amax / 7.0f;
        const float    inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const uint16_t dh  = f32_to_f16(d);
        uint8_t *      blk = dst + (size_t) b * 18u;
        std::memcpy(blk, &dh, 2);
        for (int i = 0; i < 16; ++i) {
            int q0 = (int) std::lrintf(src[b * 32 + i] * inv) + 8;
            int q1 = (int) std::lrintf(src[b * 32 + 16 + i] * inv) + 8;
            q0     = std::max(0, std::min(15, q0));
            q1     = std::max(0, std::min(15, q1));
            blk[2 + i] = (uint8_t) ((q0 & 0xf) | ((q1 & 0xf) << 4));
        }
    }
}

// Independent CPU Q6_K dequantizer for 256-value super-blocks (210 bytes/block).
void dequant_q6k_row(const uint8_t * row, int n_in, float * dst) {
    const int nb = n_in / 256;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * bp = row + (size_t) b * 210u;
        const uint8_t * ql = bp;
        const uint8_t * qh = bp + 128;
        const int8_t *  sc = reinterpret_cast<const int8_t *>(bp + 192);
        uint16_t dh = 0;
        std::memcpy(&dh, bp + 208, 2);
        const float d = f16_to_f32(dh);
        for (int h = 0; h < 2; ++h) {
            for (int q = 0; q < 4; ++q) {
                for (int l = 0; l < 32; ++l) {
                    const uint8_t low4 = (uint8_t) ((ql[64 * h + 32 * (q & 1) + l] >> (4 * (q >> 1))) & 0xfu);
                    const uint8_t hi2  = (uint8_t) ((qh[32 * h + l] >> (2 * q)) & 0x3u);
                    const int     qv   = (int) (low4 | (hi2 << 4)) - 32;
                    const int     si   = 8 * h + 2 * q + (l >> 4);
                    dst[b * 256 + 128 * h + 32 * q + l] = d * (float) sc[si] * (float) qv;
                }
            }
        }
    }
}

// Independent CPU Q8_1 packer matching P1.3 contract (explicit NaN scale on non-finite, exact tiny scaling).
void cpu_q8_pack_block(const float * x32, int32_t out_w[8], float & out_d) {
    float amax = 0.0f;
    bool  bad  = false;
    for (int i = 0; i < 32; ++i) {
        if (!std::isfinite(x32[i])) {
            bad = true;
        } else {
            amax = std::max(amax, std::fabs(x32[i]));
        }
    }
    if (bad) {
        out_d = std::numeric_limits<float>::quiet_NaN();
        for (int w = 0; w < 8; ++w) out_w[w] = 0;
        return;
    }
    const float d   = amax * (1.0f / 127.0f);
    const float inv = (amax > 0.0f && std::isfinite(127.0f / amax)) ? (127.0f / amax) : 0.0f;
    out_d           = d;
    for (int w = 0; w < 8; ++w) {
        uint32_t packed = 0u;
        for (int k = 0; k < 4; ++k) {
            const float x = x32[w * 4 + k];
            float       s = (inv > 0.0f) ? (x * inv) : ((amax > 0.0f) ? ((x / amax) * 127.0f) : 0.0f);
            if (!std::isfinite(s)) s = 0.0f;
            if (s > 127.0f) s = 127.0f;
            if (s < -127.0f) s = -127.0f;
            const int qi = (int) std::rintf(s);
            packed |= (uint32_t) (uint8_t) (int8_t) qi << (8 * k);
        }
        out_w[w] = (int32_t) packed;
    }
}

// Independent CPU NVFP4 dequantizer (36 bytes per 64 values).
void dequant_nvfp4_row(const uint8_t * row, int n_in, float * dst) {
    const int nb = n_in / 64;
    for (int b = 0; b < nb; ++b) {
        const uint8_t * bp = row + (size_t) b * 36u;
        for (int s = 0; s < 4; ++s) {
            const float     d  = ue4m3_half_to_f32(bp[s]);
            const uint8_t * qs = bp + 4 + 8 * s;
            for (int i = 0; i < 16; ++i) {
                const uint32_t nib = ((uint32_t) qs[i & 7] >> ((i >> 3) << 2)) & 15u;
                dst[b * 64 + s * 16 + i] = (float) mq::fp4.twiceE2M1[nib] * d;
            }
        }
    }
}

struct Metrics {
    double cos     = 1.0;
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    bool   bit_eq  = true;
    int    non_fin = 0;
};

Metrics compare(const std::vector<float> & a, const std::vector<float> & b, size_t expected_len) {
    Metrics m;
    if (expected_len == 0u || a.size() != expected_len || b.size() != expected_len) {
        m.non_fin = 1;
        m.bit_eq  = false;
        m.cos     = 0.0;
        m.rel_l2  = 1.0;
        m.max_abs = std::numeric_limits<double>::infinity();
        return m;
    }
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++m.non_fin;
            m.bit_eq = false;
            continue;
        }
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) m.bit_eq = false;
        const double d = (double) a[i] - (double) b[i];
        m.max_abs = std::max(m.max_abs, std::fabs(d));
        diff2 += d * d;
        dot += (double) a[i] * (double) b[i];
        na  += (double) a[i] * (double) a[i];
        nb  += (double) b[i] * (double) b[i];
    }
    if (na > 0.0 && nb > 0.0) {
        m.cos    = dot / (std::sqrt(na) * std::sqrt(nb));
        m.rel_l2 = std::sqrt(diff2) / std::sqrt(nb);
    } else if (na == 0.0 && nb == 0.0) {
        m.cos    = 1.0;
        m.rel_l2 = 0.0;
    } else {
        m.cos    = 0.0;
        m.rel_l2 = 1.0;
    }
    return m;
}

uint16_t host_u8_to_f16_bits(uint32_t v, int shift) {
    if (v == 0u) return 0u;
    int msb = 0;
    uint32_t t = v;
    while (t > 1u) { t >>= 1; ++msb; }
    const uint32_t exp  = (uint32_t) (15 + msb - shift);
    const uint32_t frac = ((v << (10 - msb)) & 0x3ffu);
    return (uint16_t) ((exp << 10) | frac);
}

// =============================================================================
// 0. Host-side portable checks (LUTs, StepGraphKey N1.1, multi_gpu_plan P1.9)
// =============================================================================
void run_host_portable_suite() {
    std::printf("\n=== Host Portable Adversarial Checks (LUTs, N1.1, P1.9) ===\n");

    // 0a. Exhaustive IQ2_XXS (256x8), IQ3_XXS (256x4), IQ3_S (512x4) LUT verification vs mq::books.magnitudes.
    {
        bool lut_ok = true;
        for (int i = 0; i < 256 && lut_ok; ++i) {
            const uint64_t g = mq::books.magnitudes.twoRows256[i];
            for (int k = 0; k < 8; ++k) {
                const uint32_t raw = (uint32_t) ((g >> (8 * k)) & 0xffu);
                const uint16_t h16 = host_u8_to_f16_bits(raw, 2);
                const float    got = f16_to_f32(h16);
                const float    ref = (float) raw * 0.25f;
                if (got != ref || h16 != f32_to_f16(ref)) lut_ok = false;
            }
        }
        for (int i = 0; i < 256 && lut_ok; ++i) {
            const uint32_t g3 = mq::books.magnitudes.threeRows256[i];
            for (int k = 0; k < 4; ++k) {
                const uint32_t raw = (g3 >> (8 * k)) & 0xffu;
                const uint16_t h16 = host_u8_to_f16_bits(raw, 1);
                const float    ref = (float) raw * 0.5f;
                if (f16_to_f32(h16) != ref || h16 != f32_to_f16(ref)) lut_ok = false;
            }
        }
        for (int i = 0; i < 512 && lut_ok; ++i) {
            const uint32_t g3 = mq::books.magnitudes.threeRows512[i];
            for (int k = 0; k < 4; ++k) {
                const uint32_t raw = (g3 >> (8 * k)) & 0xffu;
                const uint16_t h16 = host_u8_to_f16_bits(raw, 0);
                const float    ref = (float) raw;
                if (f16_to_f32(h16) != ref || h16 != f32_to_f16(ref)) lut_ok = false;
            }
        }
        check(lut_ok, "N1.5 Exhaustive IQ2_XXS (256x8) + IQ3_XXS (256x4) + IQ3_S (512x4) FP16 LUT vs mq::books");
    }

    // 0b. N1.1 StepGraphKey separates mode_flags from DS4 per-source src_mask[4] (zero mod-32 / bit-21..28 collision).
    {
        using maya::exec::StepGraphKey;
        bool ok = true;
        StepGraphKey base{};
        base.kv_cap = 256;
        base.generation = 42;
        for (uint32_t sid = 0; sid < 256; ++sid) {
            StepGraphKey ks = base;
            ks.src_mask[sid >> 6] |= (1ull << (sid & 63u));
            if (ks == base) ok = false;
            if (sid >= 32) {
                StepGraphKey km = base;
                km.src_mask[(sid - 32u) >> 6] |= (1ull << ((sid - 32u) & 63u));
                if (ks == km) ok = false;  // zero modulo-32 collision
            }
            for (uint32_t mb = 0; mb < 8; ++mb) {
                StepGraphKey kmod = base;
                kmod.mode_flags |= (1u << mb);
                if (kmod == ks || kmod == base) ok = false;  // zero mode-bit collision
            }
        }
        check(ok, "N1.1 StepGraphKey separates mode_flags from 256-bit DS4 src_mask (no bit-21..28 or mod-32 collision)");
    }

    // 0c. P1.9 Multi-GPU Hy4 expert helper restricted to verified asymmetric RDNA pairs + predecessor preserved.
    {
        using namespace maya::exec;
        DeviceBudget rdna_lead{};
        rdna_lead.device_index = 0;
        rdna_lead.arch         = "gfx1100";
        rdna_lead.integrated   = false;
        rdna_lead.usable_vram  = 22ull << 30;
        rdna_lead.bw_gbps      = 960.0;
        rdna_lead.speed_score  = 4.0;
        rdna_lead.n_cu         = 96;

        DeviceBudget rdna_apu{};
        rdna_apu.device_index  = 1;
        rdna_apu.arch          = "gfx1151";
        rdna_apu.integrated    = true;
        rdna_apu.usable_vram   = 170ull << 30;
        rdna_apu.bw_gbps       = 256.0;
        rdna_apu.speed_score   = 1.0;
        rdna_apu.n_cu          = 40;

        DeviceBudget cuda_lead = rdna_lead;
        cuda_lead.arch         = "sm_89";
        DeviceBudget cuda_big  = rdna_apu;
        cuda_big.arch          = "sm_89";
        cuda_big.integrated    = false;

        TopologyInput tin{};
        tin.module_id              = "hy4";
        tin.architecture           = "hy_v4_flash";
        tin.layer_in.n_layer       = 42;
        tin.layer_in.embed_bytes   = 512ull << 20;
        tin.layer_in.head_bytes    = 512ull << 20;
        tin.layer_in.layer_bytes.assign(42, 700ull << 20);
        tin.layer_in.atomic_with_prev.assign(42, 0u);
        tin.dense_bytes_total      = 10ull << 30;
        tin.expert_bytes_per_layer = 500ull << 20;
        tin.n_expert               = 64;
        tin.repeatable             = false;

        const auto p_rdna = plan_multi_gpu_topology({rdna_lead, rdna_apu}, tin);
        const auto p_cuda = plan_multi_gpu_topology({cuda_lead, cuda_big}, tin);

        TopologyInput tin_rep = tin;
        tin_rep.repeatable = true;
        const auto p_rep = plan_multi_gpu_topology({rdna_lead, rdna_apu}, tin_rep);

        TopologyInput tin_man = tin;
        tin_man.layer_in.manual_counts = {35u, 7u};
        const auto p_man = plan_multi_gpu_topology({rdna_lead, rdna_apu}, tin_man);

        const bool policy_ok =
            p_rdna.hy4_expert_helper &&
            !p_rdna.hy4_predecessor_layer_plan.tp.shards.empty() &&
            !p_cuda.hy4_expert_helper &&
            !p_rep.hy4_expert_helper &&
            !p_man.hy4_expert_helper &&
            p_man.layer_plan.tp.shards.size() == 2u &&
            p_man.layer_plan.tp.shards[0].count() == 35u &&
            p_man.layer_plan.tp.shards[1].count() == 7u;
        check(policy_ok, "P1.9 Hy4 expert helper auto-enabled only on verified RDNA pair, predecessor/repeatable/35,7 preserved");
    }

    // 0d. P2.3 Engram cgroup v2 mountinfo/namespace parser & per-source buffered range tracker.
    {
        using namespace maya::e2e;
        const uint64_t gib = 1ull << 30;
        const uint64_t mib = 1ull << 20;
        const std::string cg = "0::/tenant/job/worker\n";
        const std::string mi =
            "29 1 0:26 / /mnt/host-cg rw - cgroup2 cgroup2 rw\n"
            "30 1 0:26 /tenant /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n"
            "31 1 0:26 /tenant/job /sys/fs/cgroup/job rw - cgroup2 cgroup2 rw\n";
        std::map<std::string, std::string> files = {
            {"/mnt/host-cg/cgroup.controllers", "cpu memory\n"},
            {"/mnt/host-cg/tenant/memory.max", "max\n"},
            {"/mnt/host-cg/tenant/job/memory.max", std::to_string(2ull * gib) + "\n"},
            {"/mnt/host-cg/tenant/job/memory.current", std::to_string(512ull * mib) + "\n"},
            {"/mnt/host-cg/tenant/job/worker/memory.max", std::to_string(4ull * gib) + "\n"},
            {"/mnt/host-cg/tenant/job/worker/memory.current", std::to_string(1ull * gib) + "\n"},
            {"/sys/fs/cgroup/memory.max", "max\n"},
            {"/sys/fs/cgroup/job/worker/memory.max", std::to_string(4ull * gib) + "\n"},
            {"/sys/fs/cgroup/job/worker/memory.current", std::to_string(1ull * gib) + "\n"},
            {"/sys/fs/cgroup/job/memory.max", std::to_string(2ull * gib) + "\n"},
            {"/sys/fs/cgroup/job/memory.current", std::to_string(512ull * mib) + "\n"},
        };
        auto reader = [&](const std::string &p, std::string &out) -> EngramCgroupReadStatus {
            auto it = files.find(p);
            if (it == files.end()) return EngramCgroupReadStatus::NotFound;
            out = it->second;
            return EngramCgroupReadStatus::Ok;
        };
        const uint64_t hr_sub = compute_engram_host_headroom_from_proc(16ull * gib, cg, mi, reader, 256ull * mib);

        // Broader mount (/mnt/host-cg, root /) exposing tighter /tenant limit above /sys/fs/cgroup/job!
        files["/mnt/host-cg/tenant/memory.max"]     = std::to_string(1ull * gib) + "\n";
        files["/mnt/host-cg/tenant/memory.current"] = std::to_string(1ull * gib) + "\n";
        const uint64_t hr_broader_zero = compute_engram_host_headroom_from_proc(16ull * gib, cg, mi, reader, 0ull);
        files["/mnt/host-cg/tenant/memory.current"] = std::to_string(768ull * mib) + "\n";
        const uint64_t hr_broader_tight = compute_engram_host_headroom_from_proc(16ull * gib, cg, mi, reader, 0ull);

        auto deny_reader = [&](const std::string &p, std::string &) -> EngramCgroupReadStatus {
            return (p.find("memory.max") != std::string::npos) ? EngramCgroupReadStatus::Unreadable
                                                               : EngramCgroupReadStatus::NotFound;
        };
        const uint64_t hr_deny = compute_engram_host_headroom_from_proc(
            8ull * gib, "0::/\n", "30 1 0:26 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n", deny_reader, 0ull);

        auto subroot_missing = [&](const std::string &p, std::string &out) -> EngramCgroupReadStatus {
            if (p == "/sys/fs/cgroup/cgroup.controllers") { out = "memory\n"; return EngramCgroupReadStatus::Ok; }
            return EngramCgroupReadStatus::NotFound;
        };
        const uint64_t hr_sub_miss = compute_engram_host_headroom_from_proc(
            8ull * gib, "0::/tenant\n", "30 1 0:26 /tenant /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n", subroot_missing, 0ull);

        EngramBufferedTracker tr;
        tr.record({"shard0.gguf", 0ull, 2ull * gib, /*buffered=*/false, "table_0"});
        tr.record({"shard0.gguf", 2ull * gib, 512ull * mib, /*buffered=*/true, "scale_0"});
        const bool tr_ok =
            (tr.total_buffered_bytes() == 512ull * mib) &&
            (tr.other_buffered_bytes_for("shard1.gguf", 0ull, 256ull * mib) == 512ull * mib) &&
            (tr.other_buffered_bytes_for("shard0.gguf", 0ull, 3ull * gib) == 0ull);
        tr.record({"shard1.gguf", 0ull, 256ull * mib, /*buffered=*/true, "scale_1"});
        const bool rb_ok = (tr.total_buffered_bytes() == 768ull * mib) && tr.erase_role("scale_1") &&
                           (tr.total_buffered_bytes() == 512ull * mib);

        // P2.3: Post-construction role-copy throw with existing role preserves existing role & bytes,
        // AND real temp-file maya::side::open_file fallback updates headroom accounting!
        bool role_and_file_ok = true;
        {
            ScopedTempDir tmp_en("maya_fix6_engram_0d");
            const std::string fpath = tmp_en.file("engram_fb.bin");
            std::vector<float> rows(4u * 16u, 2.25f);
            {
                std::ofstream ofs(fpath, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char *>(rows.data()),
                          static_cast<std::streamsize>(rows.size() * sizeof(float)));
            }
            maya::side::table_desc ftd{};
            ftd.struct_size = sizeof(ftd);
            ftd.type        = maya::side::row_f32;
            ftd.rows        = 4;
            ftd.values      = 16;
            ftd.encoded     = static_cast<uint32_t>(maya::side::row_bytes(maya::side::row_f32, 16));
            ftd.scale       = 1.0f;
            ftd.flags       = 1u;

            std::string existing_role = "scale_0";
            bool rc_threw = false;
            try {
                (void) tr.open_and_record(
                    {"file:" + fpath, 0ull, 16ull * mib, true, "scale_0"},
                    [&]() {
                        std::string err;
                        auto r = maya::side::open_file(fpath.c_str(), ftd, 0u, true, &err);
                        if (!r) { ftd.flags = 0u; r = maya::side::open_file(fpath.c_str(), ftd, 0u, false, &err); }
                        return r;
                    },
                    &existing_role,
                    [](const std::string &) -> std::string { throw std::runtime_error("role copy OOM"); });
            } catch (...) {
                rc_threw = true;
            }
            EngramBufferedTracker::Range kept{};
            if (!rc_threw || existing_role != "scale_0" || tr.total_buffered_bytes() != 512ull * mib ||
                !tr.find_role("scale_0", kept) || kept.bytes != 512ull * mib) {
                role_and_file_ok = false;
            }

            std::string new_role;
            const uint64_t fbytes = static_cast<uint64_t>(rows.size() * sizeof(float));
            auto fr = tr.open_and_record(
                {"file:" + fpath, 0ull, fbytes, true, "real_fb_0d"},
                [&]() {
                    std::string err;
                    ftd.flags = 1u;
                    auto r = maya::side::open_file(fpath.c_str(), ftd, 0u, true, &err);
                    if (!r) { ftd.flags = 0u; r = maya::side::open_file(fpath.c_str(), ftd, 0u, false, &err); }
                    return r;
                },
                &new_role);
            if (!fr || new_role != "real_fb_0d") {
                role_and_file_ok = false;
            } else {
                std::vector<float> got_r(16, 0.0f);
                const uint32_t rid = 0u;
                fr->gather(&rid, 1u, got_r.data(), 16u);
                (void) tr.sync_reader_role(new_role, fr.get());
                const uint64_t expect_tot = fr->direct_io() ? (512ull * mib) : (512ull * mib + fbytes);
                if (std::fabs(got_r[0] - 2.25f) > 1e-6f || tr.total_buffered_bytes() != expect_tot) {
                    role_and_file_ok = false;
                }
            }
        }
        check(hr_sub == (1536ull - 256ull) * mib && hr_broader_zero == 0ull && hr_broader_tight == 256ull * mib &&
                  hr_deny == 0ull && hr_sub_miss == 0ull && tr_ok && rb_ok && role_and_file_ok,
              "P2.3 Engram mountinfo multi-mount ancestor tightening, fail-closed, role-copy rollback & real temp-file fallback");
    }

    // 0e. P1.9 Hy4 helper production hy4_helper_fits_live_vram admission predicate (exact bytes & -1/0/+1 B).
    {
        using maya::e2e::gpu_model;
        uint64_t r_init = 0, r_reuse = 0, r_grow = 0, r_ovf = 0, prod_req = 0;
        const uint64_t slabs = 512ull << 20, margin = 64ull << 20;
        auto exact_scratch = [](uint64_t ct, uint64_t nlat, uint64_t kc, uint64_t ffe) -> uint64_t {
            const uint64_t tx_b  = (ct * nlat + 2ull * ct * kc) * sizeof(float);
            const uint64_t he_b  = (ct * kc * ffe) * sizeof(float);
            const uint64_t de_b  = (ct * kc * nlat) * sizeof(float);
            const uint64_t lat_b = (ct * nlat) * sizeof(float);
            return tx_b + he_b + de_b + 2ull * lat_b;
        };
        const uint64_t exp_init  = slabs + exact_scratch(32u, 256u, 8u, 2048u) + 16384ull * sizeof(float) + margin;
        const uint64_t exp_reuse = slabs + margin;
        const uint64_t exp_grow  = exact_scratch(64u, 256u, 8u, 2048u) + margin;
        const bool ok =
            gpu_model::hy4_helper_incremental_fit_bytes(slabs, 0u, 32u, 256u, 8u, 2048u, 16384u, 0u, margin, r_init) &&
            gpu_model::hy4_helper_incremental_fit_bytes(slabs, 32u, 32u, 256u, 8u, 2048u, 16384u, 16384u, margin, r_reuse) &&
            gpu_model::hy4_helper_incremental_fit_bytes(0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, r_grow) &&
            !gpu_model::hy4_helper_incremental_fit_bytes(UINT64_MAX - 16ull, 0u, 32u, 256u, 8u, 2048u, 0u, 0u, margin, r_ovf) &&
            (r_init == exp_init) && (r_reuse == exp_reuse) && (r_grow == exp_grow) &&
            !gpu_model::hy4_helper_fits_live_vram(4ull << 30, exp_grow - 1ull, 0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, true, &prod_req) &&
            gpu_model::hy4_helper_fits_live_vram(4ull << 30, exp_grow, 0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, true, &prod_req) &&
            gpu_model::hy4_helper_fits_live_vram(4ull << 30, exp_grow + 1ull, 0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, true, &prod_req) &&
            !gpu_model::hy4_helper_fits_live_vram(0ull, exp_grow + 1ull, 0ull, 32u, 64u, 256u, 8u, 2048u, 0u, 0u, margin, true, &prod_req) &&
            !gpu_model::hy4_helper_fits_live_vram(4ull << 30, UINT64_MAX, UINT64_MAX - 16ull, 0u, 32u, 256u, 8u, 2048u, 0u, 0u, margin, false, &prod_req);
        check(ok, "P1.9 Hy4 helper production hy4_helper_fits_live_vram: exact bytes, -1/0/+1 B threshold & overflow");
    }

    // 0f. G1.1 / F6.1.6 / N1.5: Direct host unit checks for Volta fold scratch sizing,
    //     checked 64-bit cdiv/grid-product helpers, and large-N (2,147,483,632) XMX/IMMA planners.
    {
        q4_gpu_caps cap{};
        cap.n_cu           = 80;
        cap.cc             = 70;
        cap.warp           = 32;
        cap.smem_per_block = 49152;
        cap.fitq_tc_f16    = true;
        cap.fitq_tc_min_t  = 16;
        constexpr int32_t BIG_N = 2147483632;  // INT32_MAX - 15 (multiple of 16)
        int32_t q_ok = 0, p_ok = 0;
        const bool v70_pol =
            q4_fitq_v70_fold_needs_part(2048, 128, 64, false, false) &&
            q4_fitq_v70_fold_needs_part(2048, 128, 128, true, false) &&
            q4_fitq_v70_fold_needs_part(2048, 128, 128, false, true) &&
            !q4_fitq_v70_fold_needs_part(2048, 128, 128, false, false) &&
            !q4_fitq_v70_fold_needs_part(1024, 128, 64, false, true);
        const bool v70_scr =
            q4_fitq_mm_min_floats(64, 2048, 128, 128, false, true, &cap) ==
                q4_fitq_mm_min_floats(64, 2048, 128, 128, false, true, &cap, true) &&
            q4_fitq_mm_min_floats(64, 2048, 128, 128, true, true, &cap) ==
                q4_fitq_mm_min_floats(64, 2048, 128, 128, true, true, &cap, true) &&
            q4_fitq_mm_min_floats(64, 1024, 128, 128, false, true, &cap) + q4_fitq_align4(128ull) ==
                q4_fitq_mm_min_floats(64, 1024, 128, 128, false, true, &cap, true);
        const bool plan_ok =
            q4_fitq_cdiv_i64(BIG_N, 128) == 16777216ll &&
            q4_fitq_checked_cdiv_i32(BIG_N, 128, q_ok) && q_ok == 16777216 &&
            !q4_fitq_checked_prod_i32(16777216ll, 256ll, p_ok) &&
            q4_fitq_checked_prod_i32(16777216ll, 64ll, p_ok) && p_ok == 1073741824 &&
            q4s_fitq_xmx_pick_bn(BIG_N, 128, false, &cap) == 64 &&
            q4s_fitq_xmx_pick_bn(BIG_N, BIG_N, false, &cap) == 64 &&
            q4s_fitq_xmx_dense_pick_bn(BIG_N, 256, &cap) == 128 &&
            q4s_fitq_xmx_dense_pick_bn(BIG_N, BIG_N, &cap) == 128 &&
            q4k_fitq_imma_plan_bn(BIG_N, 256, &cap) == 128 &&
            q4k_fitq_imma_plan_bn(BIG_N, BIG_N, &cap) == 128;
        check(v70_pol && v70_scr && plan_ok,
              "G1.1/F6.1.6/N1.5 Volta fold scratch policy & large-N (2,147,483,632) XMX/IMMA planners");
    }
}

void run_device_suite(q4_dev_ops & ops, int dev_idx) {
    using namespace maya::rdna_h41i;
    const q4_dev_info di = ops.info(dev_idx);
    const bool is_hip    = (di.backend == "hip");
    const bool is_rdna32 = (is_hip && di.caps.is_rdna_wmma && di.warp == 32);
    std::printf("\n=== H41i + RDNA/HIP R3 Suite on device %d (%s, backend=%s, arch=%s, warp=%d, rdna_wmma=%d, integrated=%d) ===\n",
                dev_idx, di.name.c_str(), di.backend.c_str(), di.arch.c_str(), di.warp,
                di.caps.is_rdna_wmma ? 1 : 0, di.integrated ? 1 : 0);

    q4_launch l_fast{dev_idx, q4_queue_compute, {}};
    l_fast.mode.fast        = true;
    l_fast.mode.prompt_fast = true;
    l_fast.mode.any_fast    = true;
    q4_launch l_rep{dev_idx, q4_queue_compute, {}};
    l_rep.mode.fast         = false;
    l_rep.mode.prompt_fast  = false;
    l_rep.mode.any_fast     = false;

    // -------------------------------------------------------------------------
    // 1. Hy4.1 RDNA int8 fused gate+up+SiLU and down+accum (#1805)
    // -------------------------------------------------------------------------
    {
        Rng rng(0x180501ull + (uint64_t) dev_idx);
        const int T = 3, NE = 8, K = 4, NIN = 256, NOUT = 128;
        const size_t rb_q8 = (size_t) (NIN / 32) * 34u;
        const size_t rb_q4 = (size_t) (NIN / 32) * 18u;

        std::vector<float> hx((size_t) T * NIN);
        for (auto & v : hx) v = rng.uniform(-1.5f, 1.5f);
        std::vector<int32_t> hsel((size_t) T * K);
        std::vector<float>   hwts((size_t) T * K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                hsel[t * K + k] = (t * 3 + k * 2) % NE;
                hwts[t * K + k] = 0.25f + 0.1f * (float) k;
            }
        }

        auto test_gu_and_down = [&](uint32_t wtype, size_t rb, const char * label) {
            const size_t rbd = (size_t) (NOUT / 32) * (wtype == q4::T_Q8_0 ? 34u : 18u);
            std::vector<uint8_t> wg((size_t) NE * NOUT * rb);
            std::vector<uint8_t> wu((size_t) NE * NOUT * rb);
            std::vector<uint8_t> wd((size_t) NE * NIN * rbd);
            std::vector<float>   row_f(std::max(NIN, NOUT));
            for (int e = 0; e < NE; ++e) {
                for (int r = 0; r < NOUT; ++r) {
                    for (int c = 0; c < NIN; ++c) row_f[c] = rng.uniform(-0.8f, 0.8f);
                    if (wtype == q4::T_Q8_0) quantize_q8_0_row(row_f.data(), NIN, wg.data() + ((size_t) e * NOUT + r) * rb);
                    else                     quantize_q4_0_row(row_f.data(), NIN, wg.data() + ((size_t) e * NOUT + r) * rb);
                    for (int c = 0; c < NIN; ++c) row_f[c] = rng.uniform(-0.8f, 0.8f);
                    if (wtype == q4::T_Q8_0) quantize_q8_0_row(row_f.data(), NIN, wu.data() + ((size_t) e * NOUT + r) * rb);
                    else                     quantize_q4_0_row(row_f.data(), NIN, wu.data() + ((size_t) e * NOUT + r) * rb);
                }
                for (int r = 0; r < NIN; ++r) {
                    for (int c = 0; c < NOUT; ++c) row_f[c] = rng.uniform(-0.8f, 0.8f);
                    if (wtype == q4::T_Q8_0) quantize_q8_0_row(row_f.data(), NOUT, wd.data() + ((size_t) e * NIN + r) * rbd);
                    else                     quantize_q4_0_row(row_f.data(), NOUT, wd.data() + ((size_t) e * NIN + r) * rbd);
                }
            }

            void * dx   = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
            void * dsel = ops.alloc(dev_idx, hsel.size() * sizeof(int32_t), q4_mem::device);
            void * dwts = ops.alloc(dev_idx, hwts.size() * sizeof(float), q4_mem::device);
            void * dwg  = ops.alloc(dev_idx, wg.size(), q4_mem::device);
            void * dwu  = ops.alloc(dev_idx, wu.size(), q4_mem::device);
            void * dwd  = ops.alloc(dev_idx, wd.size(), q4_mem::device);
            void * dyf  = ops.alloc(dev_idx, (size_t) T * K * NOUT * sizeof(float), q4_mem::device);
            void * dyr  = ops.alloc(dev_idx, (size_t) T * K * NOUT * sizeof(float), q4_mem::device);
            void * ddf  = ops.alloc(dev_idx, (size_t) T * NIN * sizeof(float), q4_mem::device);
            void * ddr  = ops.alloc(dev_idx, (size_t) T * NIN * sizeof(float), q4_mem::device);

            ops.copy(l_fast, dx, hx.data(), hx.size() * sizeof(float));
            ops.copy(l_fast, dsel, hsel.data(), hsel.size() * sizeof(int32_t));
            ops.copy(l_fast, dwts, hwts.data(), hwts.size() * sizeof(float));
            ops.copy(l_fast, dwg, wg.data(), wg.size());
            ops.copy(l_fast, dwu, wu.data(), wu.size());
            ops.copy(l_fast, dwd, wd.data(), wd.size());

            q4a_hy4 a{};
            a.op          = q4_hy4_moe_gu_clamp;
            a.T           = T;
            a.n_expert    = NE;
            a.top_k       = K;
            a.clamp_limit = 7.0f;
            a.x           = static_cast<const float *>(dx);
            a.sel_idx     = static_cast<int32_t *>(dsel);
            a.w_g.data          = static_cast<const uint8_t *>(dwg);
            a.w_g.n_in          = NIN;
            a.w_g.n_out         = NOUT;
            a.w_g.row_bytes     = rb;
            a.w_g.expert_stride = (uint64_t) NOUT * rb;
            a.w_g.type          = wtype;
            a.w_u               = a.w_g;
            a.w_u.data          = static_cast<const uint8_t *>(dwu);

            a.mode = 1;
            a.out  = static_cast<float *>(dyf);
            ops.hy4_ext(l_fast, a);

            a.mode = 0;
            a.out  = static_cast<float *>(dyr);
            ops.hy4_ext(l_rep, a);
            ops.sync(l_fast);

            std::vector<float> hyf((size_t) T * K * NOUT), hyr((size_t) T * K * NOUT);
            ops.copy(l_fast, hyf.data(), dyf, hyf.size() * sizeof(float));
            ops.copy(l_fast, hyr.data(), dyr, hyr.size() * sizeof(float));
            ops.sync(l_fast);

            const Metrics mg = compare(hyf, hyr, (size_t) T * K * NOUT);
            char msg[160];
            std::snprintf(msg, sizeof(msg), "Hy4.1 #1805 fused int8 gate+up+SiLU (%s): cos=%.6f rel_l2=%.4e max_abs=%.4e",
                          label, mg.cos, mg.rel_l2, mg.max_abs);
            check(mg.non_fin == 0 && mg.cos >= 0.999 && mg.rel_l2 < 0.05, msg);

            if (is_hip) {
                q4_wdesc wd_desc{};
                wd_desc.data          = static_cast<const uint8_t *>(dwd);
                wd_desc.n_in          = NOUT;
                wd_desc.n_out         = NIN;
                wd_desc.row_bytes     = rbd;
                wd_desc.expert_stride = (uint64_t) NIN * rbd;
                wd_desc.type          = wtype;

                void * st = stream_create(dev_idx);
                hy4_moe_down_i8(dev_idx, st, wd_desc, static_cast<const float *>(dyr),
                                static_cast<const int32_t *>(dsel), static_cast<const float *>(dwts),
                                static_cast<float *>(ddf), T, K, NE, true);
                hy4_moe_down_i8(dev_idx, st, wd_desc, static_cast<const float *>(dyr),
                                static_cast<const int32_t *>(dsel), static_cast<const float *>(dwts),
                                static_cast<float *>(ddr), T, K, NE, false);
                stream_sync(dev_idx, st);

                std::vector<float> hdf((size_t) T * NIN), hdr((size_t) T * NIN);
                ops.copy(l_fast, hdf.data(), ddf, hdf.size() * sizeof(float));
                ops.copy(l_fast, hdr.data(), ddr, hdr.size() * sizeof(float));
                ops.sync(l_fast);

                const Metrics md = compare(hdf, hdr, (size_t) T * NIN);
                std::snprintf(msg, sizeof(msg), "Hy4.1 #1805 fused int8 down+accum (%s): cos=%.6f rel_l2=%.4e max_abs=%.4e",
                              label, md.cos, md.rel_l2, md.max_abs);
                check(md.non_fin == 0 && md.cos >= 0.999 && md.rel_l2 < 0.05, msg);

                // P1.3 residual Hy4 down path: 2^-122 tiny values (finite, no overflow) & NaN propagation.
                if (wtype == q4::T_Q8_0) {
                    std::vector<float> h_tiny((size_t) T * K * NOUT, 0.0f);
                    for (int k = 0; k < K; ++k) {
                        for (int c = 0; c < NOUT; ++c) {
                            h_tiny[(0 * K + k) * NOUT + c] = (c & 1) ? -std::ldexp(1.0f, -122) : std::ldexp(1.0f, -122);
                            h_tiny[(1 * K + k) * NOUT + c] = 0.25f;
                        }
                    }
                    h_tiny[(1 * K + 0) * NOUT + 0] = std::numeric_limits<float>::quiet_NaN();
                    ops.copy(l_fast, dyr, h_tiny.data(), h_tiny.size() * sizeof(float));
                    ops.sync(l_fast);
                    hy4_moe_down_i8(dev_idx, st, wd_desc, static_cast<const float *>(dyr),
                                    static_cast<const int32_t *>(dsel), static_cast<const float *>(dwts),
                                    static_cast<float *>(ddf), T, K, NE, true);
                    hy4_moe_down_i8(dev_idx, st, wd_desc, static_cast<const float *>(dyr),
                                    static_cast<const int32_t *>(dsel), static_cast<const float *>(dwts),
                                    static_cast<float *>(ddr), T, K, NE, false);
                    stream_sync(dev_idx, st);
                    ops.copy(l_fast, hdf.data(), ddf, hdf.size() * sizeof(float));
                    ops.copy(l_fast, hdr.data(), ddr, hdr.size() * sizeof(float));
                    ops.sync(l_fast);
                    bool tiny_ok = true;
                    for (int r = 0; r < NIN; ++r) {
                        if (!std::isfinite(hdf[r])) tiny_ok = false;
                        if (std::fabs(hdf[r] - hdr[r]) > 1e-35f) tiny_ok = false;
                    }
                    bool nan_propagated = false;
                    for (int r = 0; r < NIN; ++r) {
                        if (std::isnan(hdf[NIN + r])) { nan_propagated = true; break; }
                    }
                    check(tiny_ok && nan_propagated,
                          "P1.3 Hy4 down path: 2^-122 finite parity (no reciprocal overflow) & NaN propagated");
                }
                stream_destroy(dev_idx, st);
            }

            ops.release(dev_idx, dx, q4_mem::device);
            ops.release(dev_idx, dsel, q4_mem::device);
            ops.release(dev_idx, dwts, q4_mem::device);
            ops.release(dev_idx, dwg, q4_mem::device);
            ops.release(dev_idx, dwu, q4_mem::device);
            ops.release(dev_idx, dwd, q4_mem::device);
            ops.release(dev_idx, dyf, q4_mem::device);
            ops.release(dev_idx, dyr, q4_mem::device);
            ops.release(dev_idx, ddf, q4_mem::device);
            ops.release(dev_idx, ddr, q4_mem::device);
        };

        test_gu_and_down(q4::T_Q8_0, rb_q8, "Q8_0");
        test_gu_and_down(q4::T_Q4_0, rb_q4, "Q4_0");
    }

    // -------------------------------------------------------------------------
    // 1b. Hy4.1 RDNA WMMA tiled head_mm (ragged T=33, Q8_0)
    // -------------------------------------------------------------------------
    {
        Rng rng(0x180502ull + (uint64_t) dev_idx);
        const int T = 33, H = 4, NIN = 192, NOUT = 256;
        const size_t rb = (size_t) (NIN / 32) * 34u;
        std::vector<float>   hx((size_t) T * H * NIN);
        std::vector<uint8_t> hw((size_t) H * NOUT * rb);
        std::vector<float>   row_f(NIN);
        for (auto & v : hx) v = rng.uniform(-1.0f, 1.0f);
        for (int h = 0; h < H; ++h) {
            for (int r = 0; r < NOUT; ++r) {
                for (int c = 0; c < NIN; ++c) row_f[c] = rng.uniform(-0.7f, 0.7f);
                quantize_q8_0_row(row_f.data(), NIN, hw.data() + ((size_t) h * NOUT + r) * rb);
            }
        }
        void * dx  = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
        void * dw  = ops.alloc(dev_idx, hw.size(), q4_mem::device);
        void * dyf = ops.alloc(dev_idx, (size_t) T * H * NOUT * sizeof(float), q4_mem::device);
        void * dyr = ops.alloc(dev_idx, (size_t) T * H * NOUT * sizeof(float), q4_mem::device);
        ops.copy(l_fast, dx, hx.data(), hx.size() * sizeof(float));
        ops.copy(l_fast, dw, hw.data(), hw.size());

        q4a_hy4 hm{};
        hm.op                = q4_hy4_head_mm;
        hm.T                 = T;
        hm.H                 = H;
        hm.ldx_h             = NIN;
        hm.ldy_h             = NOUT;
        hm.w_g.data          = static_cast<const uint8_t *>(dw);
        hm.w_g.n_in          = NIN;
        hm.w_g.n_out         = NOUT;
        hm.w_g.row_bytes     = rb;
        hm.w_g.expert_stride = (uint64_t) NOUT * rb;
        hm.w_g.type          = q4::T_Q8_0;
        hm.x                 = static_cast<const float *>(dx);

        hm.mode = 1;
        hm.out  = static_cast<float *>(dyf);
        ops.hy4_ext(l_fast, hm);

        hm.mode = 0;
        hm.out  = static_cast<float *>(dyr);
        ops.hy4_ext(l_rep, hm);
        ops.sync(l_fast);

        std::vector<float> hyf((size_t) T * H * NOUT), hyr((size_t) T * H * NOUT);
        ops.copy(l_fast, hyf.data(), dyf, hyf.size() * sizeof(float));
        ops.copy(l_fast, hyr.data(), dyr, hyr.size() * sizeof(float));
        ops.sync(l_fast);

        const Metrics m = compare(hyf, hyr, (size_t) T * H * NOUT);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Hy4.1 RDNA WMMA head_mm (T=33 Q8_0): cos=%.6f max_abs=%.4e", m.cos, m.max_abs);
        check(m.non_fin == 0 && m.cos >= 0.9999 && m.max_abs < 5e-2, msg);

        ops.release(dev_idx, dx, q4_mem::device);
        ops.release(dev_idx, dw, q4_mem::device);
        ops.release(dev_idx, dyf, q4_mem::device);
        ops.release(dev_idx, dyr, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 2. Hy4.1 RDNA one-pass window WMMA + split-KV attention (#1806)
    // -------------------------------------------------------------------------
    {
        Rng rng(0x180601ull + (uint64_t) dev_idx);
        const int H = 4, KL = 512, ROT = 64, KR = KL + ROT, KM = 256, KVCAP = 96;
        auto test_mla = [&](int T, int pos0, int mode, int kv_fmt, bool with_sinks, const char * label) {
            std::vector<float> hq((size_t) T * H * KR);
            std::vector<float> hkv32((size_t) KVCAP * KR);
            std::vector<uint16_t> hkv16((size_t) KVCAP * KR);
            std::vector<float> hsinks(H);
            for (auto & v : hq) v = rng.uniform(-0.8f, 0.8f);
            for (size_t i = 0; i < hkv32.size(); ++i) {
                hkv32[i] = rng.uniform(-0.8f, 0.8f);
                hkv16[i] = f32_to_f16(hkv32[i]);
            }
            for (int h = 0; h < H; ++h) hsinks[h] = rng.uniform(-0.5f, 1.5f);

            const int ldk = 24;
            std::vector<int32_t> hsel((size_t) T * ldk, 0);
            std::vector<int32_t> hnk(T, 0);
            for (int t = 0; t < T; ++t) {
                const int pos = pos0 + t;
                int cnt = 0;
                for (int j = 0; j <= pos && cnt < ldk; j += 2) hsel[t * ldk + cnt++] = j;
                hnk[t] = cnt;
            }

            void * dq   = ops.alloc(dev_idx, hq.size() * sizeof(float), q4_mem::device);
            void * dkv  = ops.alloc(dev_idx, kv_fmt == 1 ? hkv16.size() * sizeof(uint16_t) : hkv32.size() * sizeof(float), q4_mem::device);
            void * dsnk = with_sinks ? ops.alloc(dev_idx, hsinks.size() * sizeof(float), q4_mem::device) : nullptr;
            void * dsel = (mode == 1) ? ops.alloc(dev_idx, hsel.size() * sizeof(int32_t), q4_mem::device) : nullptr;
            void * dnk  = (mode == 1) ? ops.alloc(dev_idx, hnk.size() * sizeof(int32_t), q4_mem::device) : nullptr;
            void * dof  = ops.alloc(dev_idx, (size_t) T * H * KL * sizeof(float), q4_mem::device);
            void * dor  = ops.alloc(dev_idx, (size_t) T * H * KL * sizeof(float), q4_mem::device);

            ops.copy(l_fast, dq, hq.data(), hq.size() * sizeof(float));
            if (kv_fmt == 1) ops.copy(l_fast, dkv, hkv16.data(), hkv16.size() * sizeof(uint16_t));
            else             ops.copy(l_fast, dkv, hkv32.data(), hkv32.size() * sizeof(float));
            if (with_sinks) ops.copy(l_fast, dsnk, hsinks.data(), hsinks.size() * sizeof(float));
            if (mode == 1) {
                ops.copy(l_fast, dsel, hsel.data(), hsel.size() * sizeof(int32_t));
                ops.copy(l_fast, dnk, hnk.data(), hnk.size() * sizeof(int32_t));
            }

            q4a_hy4 a{};
            a.op         = q4_hy4_mla_attn;
            a.T          = T;
            a.H          = H;
            a.KM         = KM;
            a.KL         = KL;
            a.ROT        = ROT;
            a.N_SWA      = 24;
            a.pos0       = pos0;
            a.kv_fmt     = kv_fmt;
            a.kv_cap     = KVCAP;
            a.mode       = mode;
            a.ldk        = ldk;
            a.attn_scale = 1.0f / std::sqrt((float) KM);
            a.x          = static_cast<const float *>(dq);
            a.state      = static_cast<float *>(dkv);
            a.w          = static_cast<const float *>(dsnk);
            a.sel_idx    = static_cast<int32_t *>(dsel);
            a.sel_nk     = static_cast<int32_t *>(dnk);

            a.out = static_cast<float *>(dof);
            ops.hy4_ext(l_fast, a);

            a.out = static_cast<float *>(dor);
            ops.hy4_ext(l_rep, a);
            ops.sync(l_fast);

            std::vector<float> hof((size_t) T * H * KL), hor((size_t) T * H * KL);
            ops.copy(l_fast, hof.data(), dof, hof.size() * sizeof(float));
            ops.copy(l_fast, hor.data(), dor, hor.size() * sizeof(float));
            ops.sync(l_fast);

            const Metrics m = compare(hof, hor, (size_t) T * H * KL);
            char msg[160];
            std::snprintf(msg, sizeof(msg), "Hy4.1 #1806 MLA attn (%s): cos=%.6f max_abs=%.4e", label, m.cos, m.max_abs);
            check(m.non_fin == 0 && m.cos >= 0.9999 && m.max_abs < 5e-3, msg);

            ops.release(dev_idx, dq, q4_mem::device);
            ops.release(dev_idx, dkv, q4_mem::device);
            if (dsnk) ops.release(dev_idx, dsnk, q4_mem::device);
            if (dsel) ops.release(dev_idx, dsel, q4_mem::device);
            if (dnk)  ops.release(dev_idx, dnk, q4_mem::device);
            ops.release(dev_idx, dof, q4_mem::device);
            ops.release(dev_idx, dor, q4_mem::device);
        };

        test_mla(33, 12, 0, 1, true,  "SWA prefill WMMA T=33 F16+sinks");
        test_mla(33, 12, 0, 0, false, "SWA prefill WMMA T=33 F32");
        test_mla(1,  47, 0, 1, true,  "SWA decode splitKV T=1 F16+sinks");
        test_mla(4,  44, 1, 1, true,  "Indexed sparse splitKV T=4 F16+sinks");
        test_mla(1,  47, 1, 0, false, "Indexed sparse splitKV T=1 F32");
    }

    // -------------------------------------------------------------------------
    // 3. Nano (nemochonk) HIP coherent CPU-MoE graph handshake (F21)
    // -------------------------------------------------------------------------
    {
        const int max_T = 4, E = 256, K = 8;
        CoherentMoeChannel ch{};
        const bool ok_init = coherent_moe_channel_init(ch, dev_idx, max_T, E, K);
        if (is_hip) {
            check(ok_init && ch.coherent, "Nano F21 coherent CPU-MoE handshake channel init");
            if (ok_init) {
                void * st     = stream_create(dev_idx);
                void * dx     = dev_alloc(dev_idx, (size_t) max_T * E * sizeof(float));
                void * dsel   = dev_alloc(dev_idx, (size_t) max_T * K * sizeof(int32_t));
                void * dwts   = dev_alloc(dev_idx, (size_t) max_T * K * sizeof(float));
                void * daccum = dev_alloc(dev_idx, (size_t) max_T * E * sizeof(float));

                std::vector<float>   hx((size_t) max_T * E);
                std::vector<int32_t> hsel((size_t) max_T * K);
                std::vector<float>   hwts((size_t) max_T * K);
                for (int i = 0; i < max_T * E; ++i) hx[i] = 0.25f + (float) (i % 17) * 0.1f;
                for (int i = 0; i < max_T * K; ++i) { hsel[i] = i % 64; hwts[i] = 0.125f; }
                h2d(dev_idx, dx, hx.data(), hx.size() * sizeof(float));
                h2d(dev_idx, dsel, hsel.data(), hsel.size() * sizeof(int32_t));
                h2d(dev_idx, dwts, hwts.data(), hwts.size() * sizeof(float));

                graph_begin(dev_idx, st);
                nc_coherent_moe_handshake_launch(st, ch,
                                                 static_cast<const float *>(dx),
                                                 static_cast<const int32_t *>(dsel),
                                                 static_cast<const float *>(dwts),
                                                 static_cast<float *>(daccum),
                                                 max_T, 5000000u);
                void * gexec = graph_end(dev_idx, st);
                check(gexec != nullptr, "Nano F21 HIP graph capture across coherent CPU-MoE handshake");

                const int n_replays = 8;
                bool replays_ok = true;
                std::vector<float> hzero((size_t) max_T * E, 0.0f);
                for (int r = 1; r <= n_replays; ++r) {
                    const float base_val = (float) r * 0.5f;
                    std::fill(hzero.begin(), hzero.end(), base_val);
                    h2d(dev_idx, daccum, hzero.data(), hzero.size() * sizeof(float));

                    std::atomic<bool> worker_ok{false};
                    std::thread worker([&]() {
                        if (!coherent_moe_host_wait_gpu(ch, (uint32_t) r, 5000000ull)) return;
                        for (int i = 0; i < max_T * E; ++i) {
                            ch.h_cpu_out[i] = ch.h_x[i] * 2.0f + (float) (ch.h_sel[0] + r);
                        }
                        coherent_moe_host_signal_done(ch, (uint32_t) r, 0u);
                        worker_ok.store(true, std::memory_order_release);
                    });

                    graph_launch(dev_idx, gexec, st);
                    stream_sync(dev_idx, st);
                    worker.join();

                    std::vector<float> hout((size_t) max_T * E, 0.0f);
                    d2h(dev_idx, hout.data(), daccum, hout.size() * sizeof(float));
                    if (!worker_ok.load(std::memory_order_acquire) || ch.h_ctrl->status != 0u) {
                        replays_ok = false;
                    }
                    for (int i = 0; i < max_T * E; ++i) {
                        const float exp_v = base_val + hx[i] * 2.0f + (float) (hsel[0] + r);
                        if (std::fabs(hout[i] - exp_v) > 1e-5f) replays_ok = false;
                    }
                }
                check(replays_ok, "Nano F21 captured HIP graph 8x coherent CPU-MoE handshake replays (T=4)");
                graph_destroy(dev_idx, gexec);

                const float sentinel = 42.0f;
                std::fill(hzero.begin(), hzero.end(), sentinel);
                h2d(dev_idx, daccum, hzero.data(), hzero.size() * sizeof(float));
                nc_coherent_moe_handshake_launch(st, ch,
                                                 static_cast<const float *>(dx),
                                                 static_cast<const int32_t *>(dsel),
                                                 static_cast<const float *>(dwts),
                                                 static_cast<float *>(daccum),
                                                 1, 500u);
                stream_sync(dev_idx, st);
                std::vector<float> h_esc((size_t) E, 0.0f);
                d2h(dev_idx, h_esc.data(), daccum, (size_t) E * sizeof(float));
                bool esc_clean = (ch.h_ctrl->status == 1u && ch.h_ctrl->escape_hits >= 1u);
                for (int i = 0; i < E; ++i) {
                    if (h_esc[i] != sentinel) esc_clean = false;
                }
                check(esc_clean, "Nano F21 coherent handshake bounded timeout escape (no GPU hang)");

                dev_free(dev_idx, dx);
                dev_free(dev_idx, dsel);
                dev_free(dev_idx, dwts);
                dev_free(dev_idx, daccum);
                stream_destroy(dev_idx, st);
                coherent_moe_channel_destroy(ch);
            }
        } else {
            check(!ok_init && !ch.coherent,
                  "Nano F21 coherent CPU-MoE handshake cleanly unavailable on non-HIP backend (N1.4)");
        }
    }

    // -------------------------------------------------------------------------
    // 3b. Nano F21 fused single-launch router top-K + Q8_1 P=1 quant (HIP)
    // -------------------------------------------------------------------------
    if (is_hip) {
        Rng rng(0xf21001ull + (uint64_t) dev_idx);
        const int T = 4, NE = 512, K = 8, NIN = 768, NB = NIN / 32;
        std::vector<float> hlog((size_t) T * NE);
        std::vector<float> hbias(NE);
        std::vector<float> hx((size_t) T * NIN);
        for (auto & v : hlog)  v = rng.uniform(-3.0f, 3.0f);
        for (auto & v : hbias) v = rng.uniform(-0.2f, 0.2f);
        for (auto & v : hx)    v = rng.uniform(-2.0f, 2.0f);
        hlog[0 * NE + 5]  = 2.5f;
        hlog[0 * NE + 17] = 2.5f;
        hbias[5]          = 0.0f;
        hbias[17]         = 0.0f;
        hlog[1 * NE + 3]  = std::numeric_limits<float>::quiet_NaN();

        void * dlog = ops.alloc(dev_idx, hlog.size() * sizeof(float), q4_mem::device);
        void * dbs  = ops.alloc(dev_idx, hbias.size() * sizeof(float), q4_mem::device);
        void * dx   = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
        void * dsf  = ops.alloc(dev_idx, (size_t) T * K * sizeof(int32_t), q4_mem::device);
        void * dwf  = ops.alloc(dev_idx, (size_t) T * K * sizeof(float), q4_mem::device);
        void * dsr  = ops.alloc(dev_idx, (size_t) T * K * sizeof(int32_t), q4_mem::device);
        void * dwr  = ops.alloc(dev_idx, (size_t) T * K * sizeof(float), q4_mem::device);
        void * dq   = ops.alloc(dev_idx, (size_t) T * NB * 8 * sizeof(int32_t), q4_mem::device);
        void * dd   = ops.alloc(dev_idx, (size_t) T * NB * sizeof(float), q4_mem::device);
        void * ds   = ops.alloc(dev_idx, (size_t) T * NB * sizeof(float), q4_mem::device);

        ops.copy(l_fast, dlog, hlog.data(), hlog.size() * sizeof(float));
        ops.copy(l_fast, dbs, hbias.data(), hbias.size() * sizeof(float));
        ops.copy(l_fast, dx, hx.data(), hx.size() * sizeof(float));
        ops.sync(l_fast);

        void * st = stream_create(dev_idx);
        nc_fused_route_quant(dev_idx, st,
                             static_cast<const float *>(dlog), static_cast<const float *>(dbs),
                             static_cast<const float *>(dx),
                             static_cast<int32_t *>(dsf), static_cast<float *>(dwf),
                             static_cast<int32_t *>(dq), static_cast<float *>(dd), static_cast<float *>(ds),
                             T, NE, K, NIN, 0, 3.16f);
        stream_sync(dev_idx, st);
        stream_destroy(dev_idx, st);

        q4a_nc ra{};
        ra.op           = q4_nc_moe_route;
        ra.T            = T;
        ra.n_expert     = NE;
        ra.top_k        = K;
        ra.mode         = 0;
        ra.routed_scale = 3.16f;
        ra.x            = static_cast<const float *>(dlog);
        ra.x2           = static_cast<const float *>(dbs);
        ra.sel_idx      = static_cast<int32_t *>(dsr);
        ra.scores       = static_cast<float *>(dwr);
        ops.nc_ext(l_rep, ra);
        ops.sync(l_rep);

        std::vector<int32_t> hsf((size_t) T * K), hsr((size_t) T * K);
        std::vector<float>   hwf((size_t) T * K), hwr((size_t) T * K);
        std::vector<int32_t> hq_out((size_t) T * NB * 8);
        std::vector<float>   hd_out((size_t) T * NB), hs_out((size_t) T * NB);
        ops.copy(l_fast, hsf.data(), dsf, hsf.size() * sizeof(int32_t));
        ops.copy(l_fast, hsr.data(), dsr, hsr.size() * sizeof(int32_t));
        ops.copy(l_fast, hwf.data(), dwf, hwf.size() * sizeof(float));
        ops.copy(l_fast, hwr.data(), dwr, hwr.size() * sizeof(float));
        ops.copy(l_fast, hq_out.data(), dq, hq_out.size() * sizeof(int32_t));
        ops.copy(l_fast, hd_out.data(), dd, hd_out.size() * sizeof(float));
        ops.copy(l_fast, hs_out.data(), ds, hs_out.size() * sizeof(float));
        ops.sync(l_fast);

        bool route_exact = (hsf == hsr);
        for (size_t i = 0; i < hwf.size(); ++i) {
            if (std::fabs(hwf[i] - hwr[i]) > 1e-6f) route_exact = false;
        }
        bool quant_exact = true;
        for (int t = 0; t < T; ++t) {
            for (int u = 0; u < NB; ++u) {
                int32_t ref_w[8] = {};
                float   ref_d    = 0.0f;
                cpu_q8_pack_block(hx.data() + t * NIN + u * 32, ref_w, ref_d);
                if (std::fabs(hd_out[t * NB + u] - ref_d) > 1e-6f) quant_exact = false;
                int sum_q = 0;
                for (int m = 0; m < 8; ++m) {
                    const uint32_t wg = (uint32_t) hq_out[(t * NB + u) * 8 + m];
                    const uint32_t wr = (uint32_t) ref_w[m];
                    for (int k = 0; k < 4; ++k) {
                        const int got_q = (int) (int8_t) ((wg >> (8 * k)) & 0xffu);
                        const int exp_q = (int) (int8_t) ((wr >> (8 * k)) & 0xffu);
                        if (std::abs(got_q - exp_q) > 1) quant_exact = false;
                        sum_q += got_q;
                    }
                }
                if (std::fabs(hs_out[t * NB + u] - (float) sum_q) > 1e-3f) quant_exact = false;
            }
        }
        check(route_exact && quant_exact, "Nano F21 fused single-launch router top-K + Q8_1 P=1 quant parity");

        ops.release(dev_idx, dlog, q4_mem::device);
        ops.release(dev_idx, dbs, q4_mem::device);
        ops.release(dev_idx, dx, q4_mem::device);
        ops.release(dev_idx, dsf, q4_mem::device);
        ops.release(dev_idx, dwf, q4_mem::device);
        ops.release(dev_idx, dsr, q4_mem::device);
        ops.release(dev_idx, dwr, q4_mem::device);
        ops.release(dev_idx, dq, q4_mem::device);
        ops.release(dev_idx, dd, q4_mem::device);
        ops.release(dev_idx, ds, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 4. Nano RDNA register-resident multi-token GDP recurrence (T=33, D=128)
    // -------------------------------------------------------------------------
    {
        Rng rng(0xf21002ull + (uint64_t) dev_idx);
        const int T = 33, H = 4, D = 128, VD = 64, HH = 3;
        std::vector<float> hq((size_t) T * H * D);
        std::vector<float> hk((size_t) T * H * HH * D);
        std::vector<float> hv((size_t) T * H * HH * VD);
        std::vector<float> hdec((size_t) T * H);
        std::vector<float> hbet((size_t) T * H * HH);
        std::vector<float> halog(H);
        std::vector<float> hdtb(H);
        std::vector<float> hs0((size_t) H * VD * D);
        for (auto & v : hq)    v = rng.uniform(-0.2f, 0.2f);
        for (auto & v : hk)    v = rng.uniform(-0.15f, 0.15f);
        for (auto & v : hv)    v = rng.uniform(-0.2f, 0.2f);
        for (auto & v : hdec)  v = rng.uniform(-1.0f, 1.0f);
        for (auto & v : hbet)  v = rng.uniform(-1.0f, 1.0f);
        for (auto & v : halog) v = rng.uniform(-2.0f, 0.0f);
        for (auto & v : hdtb)  v = rng.uniform(-0.5f, 0.5f);
        for (auto & v : hs0)   v = rng.uniform(-0.1f, 0.1f);

        void * dq   = ops.alloc(dev_idx, hq.size() * sizeof(float), q4_mem::device);
        void * dk   = ops.alloc(dev_idx, hk.size() * sizeof(float), q4_mem::device);
        void * dv   = ops.alloc(dev_idx, hv.size() * sizeof(float), q4_mem::device);
        void * ddec = ops.alloc(dev_idx, hdec.size() * sizeof(float), q4_mem::device);
        void * dbet = ops.alloc(dev_idx, hbet.size() * sizeof(float), q4_mem::device);
        void * dal  = ops.alloc(dev_idx, halog.size() * sizeof(float), q4_mem::device);
        void * ddt  = ops.alloc(dev_idx, hdtb.size() * sizeof(float), q4_mem::device);
        void * dsf  = ops.alloc(dev_idx, hs0.size() * sizeof(float), q4_mem::device);
        void * dsr  = ops.alloc(dev_idx, hs0.size() * sizeof(float), q4_mem::device);
        void * dyf  = ops.alloc(dev_idx, (size_t) T * H * VD * sizeof(float), q4_mem::device);
        void * dyr  = ops.alloc(dev_idx, (size_t) T * H * VD * sizeof(float), q4_mem::device);

        ops.copy(l_fast, dq, hq.data(), hq.size() * sizeof(float));
        ops.copy(l_fast, dk, hk.data(), hk.size() * sizeof(float));
        ops.copy(l_fast, dv, hv.data(), hv.size() * sizeof(float));
        ops.copy(l_fast, ddec, hdec.data(), hdec.size() * sizeof(float));
        ops.copy(l_fast, dbet, hbet.data(), hbet.size() * sizeof(float));
        ops.copy(l_fast, dal, halog.data(), halog.size() * sizeof(float));
        ops.copy(l_fast, ddt, hdtb.data(), hdtb.size() * sizeof(float));
        ops.copy(l_fast, dsf, hs0.data(), hs0.size() * sizeof(float));
        ops.copy(l_fast, dsr, hs0.data(), hs0.size() * sizeof(float));

        q4a_nc ga{};
        ga.op = q4_nc_gdp_step;
        ga.T  = T;
        ga.H  = H;
        ga.D  = D;
        ga.VD = VD;
        ga.HH = HH;
        ga.x  = static_cast<const float *>(dq);
        ga.x2 = static_cast<const float *>(dk);
        ga.x3 = static_cast<const float *>(dv);
        ga.x4 = static_cast<const float *>(ddec);
        ga.x5 = static_cast<const float *>(dbet);
        ga.x6 = static_cast<const float *>(dal);
        ga.x7 = static_cast<const float *>(ddt);

        ga.state = static_cast<float *>(dsf);
        ga.out   = static_cast<float *>(dyf);
        ops.nc_ext(l_fast, ga);

        ga.state = static_cast<float *>(dsr);
        ga.out   = static_cast<float *>(dyr);
        ops.nc_ext(l_rep, ga);
        ops.sync(l_fast);

        std::vector<float> hyf((size_t) T * H * VD), hyr((size_t) T * H * VD);
        std::vector<float> hsf(hs0.size()), hsr(hs0.size());
        ops.copy(l_fast, hyf.data(), dyf, hyf.size() * sizeof(float));
        ops.copy(l_fast, hyr.data(), dyr, hyr.size() * sizeof(float));
        ops.copy(l_fast, hsf.data(), dsf, hsf.size() * sizeof(float));
        ops.copy(l_fast, hsr.data(), dsr, hsr.size() * sizeof(float));
        ops.sync(l_fast);

        const Metrics my = compare(hyf, hyr, (size_t) T * H * VD);
        const Metrics ms = compare(hsf, hsr, (size_t) H * VD * D);
        char msg[160];
        std::snprintf(msg, sizeof(msg), "Nano RDNA register-tiled GDP T=33: y_cos=%.6f y_err=%.2e s_err=%.2e",
                      my.cos, my.max_abs, ms.max_abs);
        check(my.non_fin == 0 && ms.non_fin == 0 && my.cos >= 0.99999 && my.max_abs < 1e-4 && ms.max_abs < 1e-4, msg);

        ops.release(dev_idx, dq, q4_mem::device);
        ops.release(dev_idx, dk, q4_mem::device);
        ops.release(dev_idx, dv, q4_mem::device);
        ops.release(dev_idx, ddec, q4_mem::device);
        ops.release(dev_idx, dbet, q4_mem::device);
        ops.release(dev_idx, dal, q4_mem::device);
        ops.release(dev_idx, ddt, q4_mem::device);
        ops.release(dev_idx, dsf, q4_mem::device);
        ops.release(dev_idx, dsr, q4_mem::device);
        ops.release(dev_idx, dyf, q4_mem::device);
        ops.release(dev_idx, dyr, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 5a. P0.1 + P1.1 + P1.2 + P1.3 + N2.1: DS4 wo_a Q6_K bit-exactness, independent
    // CPU Q8_1 + Q6_K ref, packed words/scales, 2^-122/subnormal/NaN, counters & refusals.
    // -------------------------------------------------------------------------
    {
        ds4_woa_counters_reset();
        const int OG = 4, OL = 19, NIN = 256, T = 3;
        const size_t rb = q4::row_bytes(q4::T_Q6_K, NIN);  // 210 bytes
        const size_t total_rows = (size_t) OG * (size_t) OL;
        std::vector<uint8_t> hw(total_rows * rb, 0u);
        Rng rng(0x50112233ull + (uint64_t) dev_idx);
        for (size_t r = 0; r < total_rows; ++r) {
            uint8_t * blk = hw.data() + r * rb;
            for (int i = 0; i < 192; ++i) blk[i] = (uint8_t) (rng.u32() & 0xffu);
            for (int i = 0; i < 16; ++i) blk[192 + i] = (uint8_t) (int8_t) ((i % 2 == 0) ? 127 : -128);
            const uint16_t d_f16 = 0x3800u;  // 0.5 in FP16
            blk[208] = (uint8_t) (d_f16 & 0xffu);
            blk[209] = (uint8_t) (d_f16 >> 8);
        }
        std::vector<float> hx((size_t) T * (size_t) OG * (size_t) NIN, 0.0f);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = (i & 1u) ? -1.0f : 1.0f;
        // Token 1 edge cases: g0=zeros, g1=2^-122, g2=subnormals, g3=NaN/+Inf/-Inf mixed.
        for (int i = 0; i < NIN; ++i) hx[(1 * OG + 0) * NIN + i] = 0.0f;
        for (int i = 0; i < NIN; ++i) {
            hx[(1 * OG + 1) * NIN + i] =
                (i % 7 == 0) ? std::ldexp(1.0f, -122) : ((i % 11 == 0) ? -std::ldexp(1.0f, -122) : 0.0f);
        }
        for (int i = 0; i < NIN; ++i) {
            hx[(1 * OG + 2) * NIN + i] = (i % 5 == 0) ? std::ldexp(1.0f, -135) : std::ldexp(-1.0f, -146);
        }
        for (int i = 0; i < NIN; ++i) hx[(1 * OG + 3) * NIN + i] = 0.25f;
        hx[(1 * OG + 3) * NIN + 0] = std::numeric_limits<float>::quiet_NaN();
        hx[(1 * OG + 3) * NIN + 1] = std::numeric_limits<float>::infinity();
        hx[(1 * OG + 3) * NIN + 2] = -std::numeric_limits<float>::infinity();

        const size_t q8_str = (size_t) (NIN >> 2) + (size_t) (NIN >> 5);
        const size_t q8_cap = (size_t) T * (size_t) OG * q8_str;
        void * dw   = ops.alloc(dev_idx, hw.size(), q4_mem::device);
        void * dx   = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
        void * dq8  = ops.alloc(dev_idx, q8_cap * sizeof(float), q4_mem::device);
        void * dy1  = ops.alloc(dev_idx, (size_t) T * total_rows * sizeof(float), q4_mem::device);
        void * dy2  = ops.alloc(dev_idx, (size_t) T * total_rows * sizeof(float), q4_mem::device);
        void * dsel = ops.alloc(dev_idx, (size_t) T * (size_t) OG * sizeof(int32_t), q4_mem::device);
        ops.copy(l_fast, dw, hw.data(), hw.size());
        ops.copy(l_fast, dx, hx.data(), hx.size() * sizeof(float));

        q4a_ds4 pr{};
        pr.op                = q4_ds4_moe_proj;
        pr.T                 = T;
        pr.E                 = (int32_t) total_rows;
        pr.top_k             = OG;
        pr.n_expert          = OG;
        pr.mode              = 2;
        pr.w_g.data          = static_cast<const uint8_t *>(dw);
        pr.w_g.type          = q4::T_Q6_K;
        pr.w_g.n_in          = NIN;
        pr.w_g.n_out         = OL;
        pr.w_g.row_bytes     = rb;
        pr.w_g.expert_stride = (uint64_t) OL * rb;
        pr.w_g.scale         = 1.0f;
        pr.x                 = static_cast<const float *>(dx);
        pr.sel_in            = static_cast<const int32_t *>(dsel);
        pr.out               = static_cast<float *>(dy1);
        pr.out2              = static_cast<float *>(dq8);
        pr.n_vec             = (int32_t) q8_cap;
        ops.ds4_ext(l_fast, pr);
        ops.sync(l_fast);
        const Ds4WoaCounters c1 = ds4_woa_counters();

        // Snapshot packed Q8_1 words & scales produced by the GPU kernel when RDNA path ran.
        std::vector<float> hq8(q8_cap, 0.0f);
        ops.copy(l_fast, hq8.data(), dq8, q8_cap * sizeof(float));
        ops.sync(l_fast);

        // Fallback via short q8 scratch (must decline RDNA path, increment fallbacks, run grouped fallback).
        pr.out   = static_cast<float *>(dy2);
        pr.n_vec = (int32_t) (q8_cap - 1u);
        bool fallback_threw = false;
        try {
            ops.ds4_ext(l_fast, pr);
            ops.sync(l_fast);
        } catch (...) {
            fallback_threw = true;
        }
        const Ds4WoaCounters c2 = ds4_woa_counters();

        // Direct refusal checks on HIP (simulated arch_ok=false, non-fast, T=32, bad pitch, negative total_rows, overlap).
        bool refusals_ok = true;
        if (is_hip) {
            void * st_tmp = stream_create(dev_idx);
            const bool r_arch = try_ds4_woa_q6k_rdna(st_tmp, false, true, pr.w_g, pr.x,
                                                     static_cast<float *>(dq8), q8_cap,
                                                     static_cast<float *>(dy1), OG, OL, T, (int32_t) total_rows);
            const bool r_fast = try_ds4_woa_q6k_rdna(st_tmp, true, false, pr.w_g, pr.x,
                                                     static_cast<float *>(dq8), q8_cap,
                                                     static_cast<float *>(dy1), OG, OL, T, (int32_t) total_rows);
            const bool r_t32  = try_ds4_woa_q6k_rdna(st_tmp, true, true, pr.w_g, pr.x,
                                                     static_cast<float *>(dq8), q8_cap,
                                                     static_cast<float *>(dy1), OG, OL, 32, (int32_t) total_rows);
            const bool r_neg  = try_ds4_woa_q6k_rdna(st_tmp, true, true, pr.w_g, pr.x,
                                                     static_cast<float *>(dq8), q8_cap,
                                                     static_cast<float *>(dy1), OG, OL, T, -1);
            const bool r_mism = try_ds4_woa_q6k_rdna(st_tmp, true, true, pr.w_g, pr.x,
                                                     static_cast<float *>(dq8), q8_cap,
                                                     static_cast<float *>(dy1), OG, OL, T, (int32_t) total_rows + 1);
            const bool r_ov   = try_ds4_woa_q6k_rdna(st_tmp, true, true, pr.w_g, pr.x,
                                                     static_cast<float *>(dq8), q8_cap,
                                                     const_cast<float *>(pr.x), OG, OL, T, (int32_t) total_rows);
            q4_wdesc bad_w = pr.w_g;
            bad_w.row_bytes = rb - 1u;
            const bool r_rb = try_ds4_woa_q6k_rdna(st_tmp, true, true, bad_w, pr.x,
                                                   static_cast<float *>(dq8), q8_cap,
                                                   static_cast<float *>(dy1), OG, OL, T, (int32_t) total_rows);
            stream_destroy(dev_idx, st_tmp);
            refusals_ok = (!r_arch && !r_fast && !r_t32 && !r_neg && !r_mism && !r_ov && !r_rb);
        }
        const Ds4WoaCounters c3 = ds4_woa_counters();

        // P1.2: malformed DS4 descriptors submitted to public ops.ds4_ext MUST throw before fallback!
        bool pub_malformed_ok = true;
        {
            auto must_throw = [&](const q4a_ds4 & bad) {
                bool threw = false;
                try {
                    ops.ds4_ext(l_fast, bad);
                } catch (...) {
                    threw = true;
                }
                if (!threw) pub_malformed_ok = false;
            };
            q4a_ds4 b1 = pr; b1.n_vec = (int32_t) q8_cap; b1.out = const_cast<float *>(pr.x);
            must_throw(b1);
            q4a_ds4 b2 = pr; b2.n_vec = (int32_t) q8_cap; b2.w_g.row_bytes = rb - 1u;
            must_throw(b2);
            q4a_ds4 b3 = pr; b3.n_vec = (int32_t) q8_cap; b3.w_g.expert_stride = (uint64_t) OL * rb - 1u;
            must_throw(b3);
            q4a_ds4 b4 = pr; b4.n_vec = (int32_t) q8_cap; b4.E = (int32_t) total_rows + 1;
            must_throw(b4);
            q4a_ds4 b5 = pr; b5.n_vec = (int32_t) q8_cap; b5.out = reinterpret_cast<float *>(dw);
            must_throw(b5);
            // P1.2: grid limit (top_k > 65535), short weight/x/out backing slices MUST throw!
            q4a_ds4 b6 = pr; b6.n_vec = (int32_t) q8_cap; b6.top_k = 70000; b6.E = 70000 * OL;
            must_throw(b6);
            void * dw_short = ops.alloc(dev_idx, rb, q4_mem::device);  // 210 B < full span!
            void * dx_short = ops.alloc(dev_idx, NIN * sizeof(float), q4_mem::device);
            void * dy_short = ops.alloc(dev_idx, total_rows * sizeof(float), q4_mem::device);
            q4a_ds4 b7 = pr; b7.n_vec = (int32_t) q8_cap; b7.w_g.data = static_cast<const uint8_t *>(dw_short);
            must_throw(b7);
            q4a_ds4 b8 = pr; b8.n_vec = (int32_t) q8_cap; b8.x = static_cast<const float *>(dx_short);
            must_throw(b8);
            q4a_ds4 b9 = pr; b9.n_vec = (int32_t) q8_cap; b9.out = static_cast<float *>(dy_short);
            must_throw(b9);
            ops.release(dev_idx, dw_short, q4_mem::device);
            ops.release(dev_idx, dx_short, q4_mem::device);
            ops.release(dev_idx, dy_short, q4_mem::device);

            // P1.2: mode-2 E == 0 normalizes cleanly to top_k * n_out and matches E == total_rows bit-exact!
            void * dy_e0 = ops.alloc(dev_idx, (size_t) T * total_rows * sizeof(float), q4_mem::device);
            q4a_ds4 pe0 = pr; pe0.E = 0; pe0.n_vec = (int32_t) q8_cap; pe0.out = static_cast<float *>(dy_e0);
            try {
                ops.ds4_ext(l_fast, pe0);
                ops.sync(l_fast);
                std::vector<float> h_e0((size_t) T * total_rows), h_ref_e0((size_t) T * total_rows);
                ops.copy(l_fast, h_e0.data(), dy_e0, h_e0.size() * sizeof(float));
                ops.copy(l_fast, h_ref_e0.data(), dy1, h_ref_e0.size() * sizeof(float));
                ops.sync(l_fast);
                for (size_t i = 0; i < h_e0.size(); ++i) {
                    const bool n1 = std::isnan(h_e0[i]), n2 = std::isnan(h_ref_e0[i]);
                    if (n1 != n2 || (!n1 && std::memcmp(&h_e0[i], &h_ref_e0[i], sizeof(float)) != 0)) {
                        pub_malformed_ok = false;
                        break;
                    }
                }
            } catch (...) {
                pub_malformed_ok = false;
            }
            ops.release(dev_idx, dy_e0, q4_mem::device);

            // P1.2: actual out2 Q8 byte-backing unit check (floats vs bytes: n_vec=144 floats requires 576 B!).
            {
                const int BT = 1, BK = 256, BOG = 2, BOL = 1;
                const size_t b_rb = q4::row_bytes(q4::T_Q6_K, BK);
                const size_t need_f = (size_t) BT * (size_t) BOG * ((size_t) (BK / 32) * 8u + (size_t) (BK / 32));  // 144 floats
                const size_t need_b = need_f * sizeof(float);  // 576 bytes
                void * b_dx   = ops.alloc(dev_idx, (size_t) BT * BOG * BK * sizeof(float), q4_mem::device);
                void * b_dw   = ops.alloc(dev_idx, (size_t) BOG * BOL * b_rb, q4_mem::device);
                void * b_dy   = ops.alloc(dev_idx, (size_t) BT * BOG * BOL * sizeof(float), q4_mem::device);
                void * b_dy_r = ops.alloc(dev_idx, (size_t) BT * BOG * BOL * sizeof(float), q4_mem::device);
                void * b_q144 = ops.alloc(dev_idx, need_f, q4_mem::device);      // 144 B (too small for 144 floats!)
                void * b_q575 = ops.alloc(dev_idx, need_b - 1u, q4_mem::device); // 575 B (-1 B boundary!)
                void * b_q576 = ops.alloc(dev_idx, need_b, q4_mem::device);      // 576 B (exact fit!)
                ops.copy(l_fast, b_dx, hx.data(), (size_t) BT * BOG * BK * sizeof(float));
                ops.copy(l_fast, b_dw, hw.data(), (size_t) BOG * BOL * b_rb);

                q4a_ds4 bq{};
                bq.op = q4_ds4_moe_proj; bq.T = BT;
                bq.n_expert = BOG; bq.top_k = BOG; bq.E = 0; bq.mode = 2;
                bq.x = static_cast<const float *>(b_dx); bq.out = static_cast<float *>(b_dy);
                bq.w_g.data = static_cast<const uint8_t *>(b_dw); bq.w_g.n_in = BK; bq.w_g.n_out = BOL;
                bq.w_g.row_bytes = b_rb; bq.w_g.expert_stride = (uint64_t) BOL * b_rb; bq.w_g.type = q4::T_Q6_K;

                // 144 B and 575 B with n_vec=144 MUST throw!
                bq.n_vec = (int32_t) need_f; bq.out2 = static_cast<float *>(b_q144); must_throw(bq);
                bq.n_vec = (int32_t) need_f; bq.out2 = static_cast<float *>(b_q575); must_throw(bq);
                // 576 B with n_vec=144 MUST succeed and launch RDNA Q8 path on RDNA32!
                const Ds4WoaCounters c_b0 = ds4_woa_counters();
                bq.n_vec = (int32_t) need_f; bq.out2 = static_cast<float *>(b_q576);
                try {
                    ops.ds4_ext(l_fast, bq);
                    ops.sync(l_fast);
                } catch (...) {
                    pub_malformed_ok = false;
                }
                const Ds4WoaCounters c_b1 = ds4_woa_counters();
                if (is_rdna32 && !(c_b1.launch_ok > c_b0.launch_ok)) pub_malformed_ok = false;
                // 144 B with honest n_vec=36 (< 144) MUST cleanly fall back to ordinary path and match!
                bq.out = static_cast<float *>(b_dy_r);
                bq.n_vec = (int32_t) (need_f / sizeof(float)); bq.out2 = static_cast<float *>(b_q144);
                try {
                    ops.ds4_ext(l_fast, bq);
                    ops.sync(l_fast);
                    std::vector<float> h_ok((size_t) BT * BOG * BOL), h_fb((size_t) BT * BOG * BOL);
                    ops.copy(l_fast, h_ok.data(), b_dy, h_ok.size() * sizeof(float));
                    ops.copy(l_fast, h_fb.data(), b_dy_r, h_fb.size() * sizeof(float));
                    ops.sync(l_fast);
                    const Metrics mb = compare(h_ok, h_fb, (size_t) BT * BOG * BOL);
                    if (mb.non_fin != 0 || mb.max_abs > 1e-2 || mb.rel_l2 > 5e-2) pub_malformed_ok = false;
                } catch (...) {
                    pub_malformed_ok = false;
                }
                const Ds4WoaCounters c_b2 = ds4_woa_counters();
                if (is_rdna32 && !(c_b2.fallbacks > c_b1.fallbacks)) pub_malformed_ok = false;

                // P2.1 / N1.5: Real routed mode (mode = 0) with valid sel_in:
                //   (1) Disjoint D2D-copied expert table MUST succeed (positive control);
                //   (2) Replacing ONLY ONE pointer with b_dy via D2D MUST throw with alias/overlap error!
                const int32_t ds4_sel[2] = {0, 1};
                const uint8_t * ds4_good_tbl[2] = {
                    static_cast<const uint8_t *>(b_dw),
                    static_cast<const uint8_t *>(b_dw) + (size_t) BOL * b_rb
                };
                const uint8_t * ds4_bad_tbl[2] = {
                    reinterpret_cast<const uint8_t *>(b_dy),
                    static_cast<const uint8_t *>(b_dw) + (size_t) BOL * b_rb
                };
                void * d_ds4_sel = ops.alloc(dev_idx, sizeof(ds4_sel), q4_mem::device);
                void * d_st_good = ops.alloc(dev_idx, sizeof(ds4_good_tbl), q4_mem::device);
                void * d_st_bad  = ops.alloc(dev_idx, sizeof(ds4_bad_tbl), q4_mem::device);
                void * d_d2d_tbl = ops.alloc(dev_idx, sizeof(ds4_bad_tbl), q4_mem::device);
                ops.copy(l_fast, d_ds4_sel, ds4_sel, sizeof(ds4_sel));
                ops.copy(l_fast, d_st_good, ds4_good_tbl, sizeof(ds4_good_tbl));
                ops.copy(l_fast, d_st_bad, ds4_bad_tbl, sizeof(ds4_bad_tbl));
                ops.copy(l_fast, d_d2d_tbl, d_st_good, sizeof(ds4_good_tbl));  // D2D disjoint control!
                q4a_ds4 b_d2d = bq;
                b_d2d.mode = 0;
                b_d2d.sel_in = static_cast<const int32_t *>(d_ds4_sel);
                b_d2d.out = static_cast<float *>(b_dy);
                b_d2d.out2 = nullptr; b_d2d.n_vec = 0;
                b_d2d.w_g.data = nullptr;
                b_d2d.w_g.experts = static_cast<const uint8_t * const *>(d_d2d_tbl);
                try {
                    ops.ds4_ext(l_fast, b_d2d);
                    ops.sync(l_fast);
                } catch (...) {
                    pub_malformed_ok = false;
                }
                // Now overwrite ONLY via D2D with single-pointer alias -> MUST throw alias/overlap error!
                ops.copy(l_fast, d_d2d_tbl, d_st_bad, sizeof(ds4_bad_tbl));
                bool ds4_alias_threw = false;
                try {
                    ops.ds4_ext(l_fast, b_d2d);
                } catch (const std::exception & ex) {
                    const std::string msg = ex.what();
                    ds4_alias_threw = (msg.find("alias") != std::string::npos || msg.find("overlap") != std::string::npos);
                }
                if (!ds4_alias_threw) pub_malformed_ok = false;

                ops.release(dev_idx, d_ds4_sel, q4_mem::device);
                ops.release(dev_idx, d_st_good, q4_mem::device);
                ops.release(dev_idx, d_st_bad, q4_mem::device);
                ops.release(dev_idx, d_d2d_tbl, q4_mem::device);
                ops.release(dev_idx, b_dx, q4_mem::device);
                ops.release(dev_idx, b_dw, q4_mem::device);
                ops.release(dev_idx, b_dy, q4_mem::device);
                ops.release(dev_idx, b_dy_r, q4_mem::device);
                ops.release(dev_idx, b_q144, q4_mem::device);
                ops.release(dev_idx, b_q575, q4_mem::device);
                ops.release(dev_idx, b_q576, q4_mem::device);
            }
        }

        std::vector<float> hy1((size_t) T * total_rows), hy2((size_t) T * total_rows);
        ops.copy(l_fast, hy1.data(), dy1, hy1.size() * sizeof(float));
        ops.copy(l_fast, hy2.data(), dy2, hy2.size() * sizeof(float));
        ops.sync(l_fast);

        // Independent CPU reference: Q6_K dequant * Q8_1-reconstructed input, and packed Q8 word/scale check.
        bool cpu_ref_ok = true;
        bool bit_exact_finite = true;
        bool nan_flagged_ok = true;
        std::vector<float> w_deq(NIN), x_q8_rec(NIN);
        for (int t = 0; t < T; ++t) {
            for (int g = 0; g < OG; ++g) {
                const bool is_nan_grp = (t == 1 && g == 3);
                const size_t row_id = (size_t) t * OG + (size_t) g;
                // Reconstruct Q8_1 input on CPU to isolate quantization from reduction order!
                for (int b = 0; b < (NIN >> 5); ++b) {
                    int32_t ref_w[8] = {};
                    float   ref_d    = 0.0f;
                    cpu_q8_pack_block(hx.data() + row_id * NIN + b * 32, ref_w, ref_d);
                    for (int m = 0; m < 8; ++m) {
                        const uint32_t pw = (uint32_t) ref_w[m];
                        for (int k = 0; k < 4; ++k) {
                            const int8_t qv = (int8_t) ((pw >> (8 * k)) & 0xffu);
                            x_q8_rec[b * 32 + m * 4 + k] = (float) qv * ref_d;
                        }
                    }
                    // Verify packed Q8_1 words & scales directly when RDNA fast path ran!
                    if (is_rdna32) {
                        const float * q8_row = hq8.data() + row_id * q8_str;
                        const int32_t * q8_w = reinterpret_cast<const int32_t *>(q8_row);
                        const float * q8_d   = q8_row + (NIN >> 2);
                        if (std::isnan(ref_d)) {
                            if (!std::isnan(q8_d[b])) nan_flagged_ok = false;
                        } else {
                            if (!std::isfinite(q8_d[b])) cpu_ref_ok = false;
                            if (std::fabs(q8_d[b] - ref_d) > std::max(1e-37f, std::fabs(ref_d) * 1e-5f)) cpu_ref_ok = false;
                            for (int m = 0; m < 8; ++m) {
                                if (q8_w[b * 8 + m] != ref_w[m]) cpu_ref_ok = false;
                            }
                        }
                    }
                }
                for (int r = 0; r < OL; ++r) {
                    const size_t idx = (size_t) t * total_rows + (size_t) g * OL + (size_t) r;
                    if (is_nan_grp) {
                        // Non-finite input must explicitly produce NaN (never silently zeroed!).
                        if (!std::isnan(hy1[idx]) || !std::isnan(hy2[idx])) nan_flagged_ok = false;
                    } else {
                        if (!std::isfinite(hy1[idx]) || !std::isfinite(hy2[idx])) cpu_ref_ok = false;
                        // P1.1: restored 8-lane ordered Q6_K kernel must be 0-ULP bit-exact with fallback!
                        if (std::memcmp(&hy1[idx], &hy2[idx], sizeof(float)) != 0) bit_exact_finite = false;
                        dequant_q6k_row(hw.data() + ((size_t) g * OL + (size_t) r) * rb, NIN, w_deq.data());
                        double ref_dot = 0.0, ref_q8_dot = 0.0;
                        for (int c = 0; c < NIN; ++c) {
                            ref_dot    += (double) w_deq[c] * (double) hx[row_id * NIN + (size_t) c];
                            ref_q8_dot += (double) w_deq[c] * (double) x_q8_rec[(size_t) c];
                        }
                        const double tol = std::max(1e-34, std::fabs(ref_dot) * 0.03 + 1e-4 * (t == 1 ? 0.0 : 1.0));
                        const double tol_q8 = std::max(1e-35, std::fabs(ref_q8_dot) * 1e-4 + (t == 1 ? 0.0 : 1e-4));
                        if (std::fabs((double) hy1[idx] - ref_dot) > tol ||
                            std::fabs((double) hy1[idx] - ref_q8_dot) > tol_q8) {
                            cpu_ref_ok = false;
                        }
                    }
                }
            }
        }
        bool cnt_ok = true;
        if (is_rdna32) {
            cnt_ok = (c1.attempts == 1u && c1.submissions == 1u && c1.launch_ok == 1u && c1.refusals == 0u && c1.fallbacks == 0u) &&
                     (c2.attempts == 2u && c2.refusals == 1u && c2.submissions == 1u && c2.fallbacks == 1u) &&
                     (c3.refusals == 8u);
        } else if (is_hip) {
            cnt_ok = (c1.launch_ok == 0u && c1.fallbacks == 1u && c2.fallbacks == 2u);
        }
        check(!fallback_threw && refusals_ok && pub_malformed_ok && cnt_ok && cpu_ref_ok && bit_exact_finite && nan_flagged_ok,
              "P0.1/P1.1/P1.2/P1.3/N2.1 DS4 wo_a Q6_K: 0-ULP bit-exact, Q8_1-reconstructed CPU ref, E==0, short backing/grid throws, counters");

        ops.release(dev_idx, dw, q4_mem::device);
        ops.release(dev_idx, dx, q4_mem::device);
        ops.release(dev_idx, dq8, q4_mem::device);
        ops.release(dev_idx, dy1, q4_mem::device);
        ops.release(dev_idx, dy2, q4_mem::device);
        ops.release(dev_idx, dsel, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 5b. P0.2: Hy4 hc_pre mode 2 real output verification vs mode 1 & CPU ref (T=17, 33) + guards.
    // -------------------------------------------------------------------------
    {
        Rng rng(0x50223344ull + (uint64_t) dev_idx);
        const int HC = 4, E = 256, HE = HC * E, TMAX = 33;
        std::vector<float> hx((size_t) TMAX * HE);
        std::vector<uint16_t> hfn((size_t) 8 * HE);
        std::vector<float> hb(8), hs(2), hw(E);
        for (auto & v : hx)  v = rng.uniform(-0.6f, 0.6f);
        for (auto & v : hfn) v = f32_to_bf16(rng.uniform(-0.15f, 0.15f));
        for (auto & v : hb)  v = rng.uniform(-0.3f, 0.3f);
        hs[0] = 0.75f; hs[1] = 1.25f;
        for (auto & v : hw)  v = rng.uniform(0.5f, 1.5f);

        void * dx   = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
        void * dfn  = ops.alloc(dev_idx, hfn.size() * sizeof(uint16_t), q4_mem::device);
        void * db   = ops.alloc(dev_idx, hb.size() * sizeof(float), q4_mem::device);
        void * ds   = ops.alloc(dev_idx, hs.size() * sizeof(float), q4_mem::device);
        void * dw   = ops.alloc(dev_idx, hw.size() * sizeof(float), q4_mem::device);
        void * ddot = ops.alloc(dev_idx, (size_t) TMAX * 8u * sizeof(float), q4_mem::device);
        void * do1  = ops.alloc(dev_idx, (size_t) TMAX * E * sizeof(float), q4_mem::device);
        void * do2  = ops.alloc(dev_idx, (size_t) TMAX * HC * sizeof(float), q4_mem::device);
        void * dr1  = ops.alloc(dev_idx, (size_t) TMAX * E * sizeof(float), q4_mem::device);
        void * dr2  = ops.alloc(dev_idx, (size_t) TMAX * HC * sizeof(float), q4_mem::device);
        ops.copy(l_fast, dx, hx.data(), hx.size() * sizeof(float));
        ops.copy(l_fast, dfn, hfn.data(), hfn.size() * sizeof(uint16_t));
        ops.copy(l_fast, db, hb.data(), hb.size() * sizeof(float));
        ops.copy(l_fast, ds, hs.data(), hs.size() * sizeof(float));
        ops.copy(l_fast, dw, hw.data(), hw.size() * sizeof(float));

        q4a_hy4 ha{};
        ha.op     = q4_hy4_hc_pre;
        ha.E      = E;
        ha.HC     = HC;
        ha.mode   = 2;
        ha.eps    = 1e-6f;
        ha.hc_eps = 1e-3f;
        ha.hc_mag = 2.0f;
        ha.x      = static_cast<const float *>(dx);
        ha.x2     = nullptr;
        ha.x3     = static_cast<const float *>(db);
        ha.x4     = static_cast<const float *>(ds);
        ha.w      = static_cast<const float *>(dw);
        ha.out    = static_cast<float *>(do1);
        ha.out2   = static_cast<float *>(do2);
        ha.w_g.data      = static_cast<const uint8_t *>(dfn);
        ha.w_g.type      = q4::T_BF16;
        ha.w_g.n_in      = HE;
        ha.w_g.n_out     = 8;
        ha.w_g.row_bytes = (uint64_t) HE * sizeof(uint16_t);

        bool t16_rejected = false;
        ha.T = 16;
        try { ops.hy4_ext(l_fast, ha); } catch (...) { t16_rejected = true; }
        bool rep_rejected = false;
        ha.T = 17;
        try { ops.hy4_ext(l_rep, ha); } catch (...) { rep_rejected = true; }

        bool values_ok = true;
        q4_launch l_pfast = l_fast;
        l_pfast.mode.prompt_fast = 1;
        for (int T_cur : {17, 33}) {
            for (int use_w : {1, 0}) {
                ha.T = T_cur;
                ha.w = use_w ? static_cast<const float *>(dw) : nullptr;
                // Compute dots on CPU for mode 1 reference (and full CPU reference).
                std::vector<float> h_dots((size_t) T_cur * 8u, 0.0f);
                std::vector<float> cpu_o1((size_t) T_cur * E, 0.0f);
                std::vector<float> cpu_o2((size_t) T_cur * HC, 0.0f);
                for (int t = 0; t < T_cur; ++t) {
                    double ss = 0.0;
                    for (int k = 0; k < HE; ++k) ss += (double) hx[t * HE + k] * (double) hx[t * HE + k];
                    const float inv_r = 1.0f / std::sqrt((float) (ss / (double) HE) + ha.eps);
                    float pre[4] = {}, post[4] = {};
                    for (int r = 0; r < 8; ++r) {
                        double dot = 0.0;
                        for (int k = 0; k < HE; ++k) dot += (double) bf16_to_f32(hfn[r * HE + k]) * (double) hx[t * HE + k];
                        h_dots[t * 8 + r] = (float) dot;
                        const float sc = (r < 4) ? hs[0] : hs[1];
                        const float g  = 1.0f / (1.0f + std::exp(-((float) dot * inv_r * sc + hb[r])));
                        if (r < 4) pre[r] = g + ha.hc_eps;
                        else       post[r - 4] = ha.hc_mag * g + ha.hc_eps;
                    }
                    for (int s = 0; s < HC; ++s) cpu_o2[t * HC + s] = post[s];
                    std::vector<float> mix(E, 0.0f);
                    double ms = 0.0;
                    for (int e = 0; e < E; ++e) {
                        float acc = 0.0f;
                        for (int s = 0; s < HC; ++s) acc += pre[s] * hx[t * HE + s * E + e];
                        mix[e] = acc;
                        ms += (double) acc * (double) acc;
                    }
                    const float rstd = 1.0f / std::sqrt((float) (ms / (double) E) + ha.eps);
                    for (int e = 0; e < E; ++e) {
                        cpu_o1[t * E + e] = use_w ? (mix[e] * rstd * hw[e]) : mix[e];
                    }
                }
                ops.copy(l_fast, ddot, h_dots.data(), h_dots.size() * sizeof(float));

                q4a_hy4 href = ha;
                href.mode = 1;
                href.x2   = static_cast<const float *>(ddot);
                href.out  = static_cast<float *>(dr1);
                href.out2 = static_cast<float *>(dr2);
                ops.hy4_ext(l_fast, href);

                if (is_rdna32) {
                    ha.mode = 2;
                    ha.out  = static_cast<float *>(do1);
                    ha.out2 = static_cast<float *>(do2);
                    ops.hy4_ext(l_pfast, ha);
                    ops.sync(l_pfast);
                    std::vector<float> ho1((size_t) T_cur * E), ho2((size_t) T_cur * HC);
                    std::vector<float> hr1((size_t) T_cur * E), hr2((size_t) T_cur * HC);
                    ops.copy(l_pfast, ho1.data(), do1, ho1.size() * sizeof(float));
                    ops.copy(l_pfast, ho2.data(), do2, ho2.size() * sizeof(float));
                    ops.copy(l_pfast, hr1.data(), dr1, hr1.size() * sizeof(float));
                    ops.copy(l_pfast, hr2.data(), dr2, hr2.size() * sizeof(float));
                    ops.sync(l_pfast);
                    const Metrics m1  = compare(ho1, hr1, (size_t) T_cur * E);
                    const Metrics m2  = compare(ho2, hr2, (size_t) T_cur * HC);
                    const Metrics mc1 = compare(ho1, cpu_o1, (size_t) T_cur * E);
                    const Metrics mc2 = compare(ho2, cpu_o2, (size_t) T_cur * HC);
                    if (m1.non_fin || m2.non_fin || mc1.non_fin || mc2.non_fin ||
                        m1.max_abs > 1e-4 || m2.max_abs > 1e-4 ||
                        mc1.max_abs > 1e-4 || mc2.max_abs > 1e-4) {
                        values_ok = false;
                    }
                } else {
                    bool non_rdna_rejected = false;
                    ha.mode = 2;
                    try { ops.hy4_ext(l_pfast, ha); } catch (...) { non_rdna_rejected = true; }
                    if (!non_rdna_rejected) values_ok = false;
                }
            }
        }
        check(t16_rejected && rep_rejected && values_ok,
              "P0.2 Hy4 hc_pre mode 2 values verified vs mode 1 & CPU ref (T=17,33; w/no-w) + T=16/repeatable/arch guards");

        ops.release(dev_idx, dx, q4_mem::device);
        ops.release(dev_idx, dfn, q4_mem::device);
        ops.release(dev_idx, db, q4_mem::device);
        ops.release(dev_idx, ds, q4_mem::device);
        ops.release(dev_idx, dw, q4_mem::device);
        ops.release(dev_idx, ddot, q4_mem::device);
        ops.release(dev_idx, do1, q4_mem::device);
        ops.release(dev_idx, do2, q4_mem::device);
        ops.release(dev_idx, dr1, q4_mem::device);
        ops.release(dev_idx, dr2, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 5c. P0.3: Hy4 ix_pool wrap & bounds (KVCAP=16, pos0=0..15, T=1..8) with poison sentinels & CPU ref.
    // -------------------------------------------------------------------------
    {
        const int ID = 128, ROT = 64, KP = 4, KVCAP = 16, MAXP = KVCAP / KP;
        Rng rng(0x50334455ull + (uint64_t) dev_idx);
        std::vector<float> h_ivg((size_t) KVCAP * 2 * ID);
        std::vector<float> h_ape((size_t) KP * ID);
        std::vector<float> h_pn((size_t) ID);
        for (auto & v : h_ivg) v = rng.uniform(-0.5f, 0.5f);
        for (auto & v : h_ape) v = rng.uniform(-0.2f, 0.2f);
        for (auto & v : h_pn)  v = rng.uniform(0.5f, 1.5f);

        void * d_ivg = ops.alloc(dev_idx, h_ivg.size() * sizeof(float), q4_mem::device);
        void * d_ape = ops.alloc(dev_idx, h_ape.size() * sizeof(float), q4_mem::device);
        void * d_pn  = ops.alloc(dev_idx, h_pn.size() * sizeof(float), q4_mem::device);
        void * d_p1  = ops.alloc(dev_idx, (size_t) MAXP * ID * sizeof(float), q4_mem::device);
        void * d_p2  = ops.alloc(dev_idx, (size_t) MAXP * ID * sizeof(float), q4_mem::device);
        void * d_pos = ops.alloc(dev_idx, sizeof(int32_t), q4_mem::device);
        ops.copy(l_fast, d_ivg, h_ivg.data(), h_ivg.size() * sizeof(float));
        ops.copy(l_fast, d_ape, h_ape.data(), h_ape.size() * sizeof(float));
        ops.copy(l_fast, d_pn, h_pn.data(), h_pn.size() * sizeof(float));

        const float rope_log_base = std::log(10000.0f);
        auto cpu_ix_pool_group = [&](int g, std::vector<float> & out_row) {
            out_row.assign((size_t) ID, 0.0f);
            double ss = 0.0;
            for (int c = 0; c < ID; ++c) {
                float lg[16];
                float mx = -std::numeric_limits<float>::max();
                for (int r = 0; r < KP; ++r) {
                    const int pos = g * KP + r;
                    const float v = h_ivg[(size_t) pos * 2 * ID + (size_t) ID + (size_t) c] +
                                    h_ape[(size_t) r * ID + (size_t) c];
                    lg[r] = v;
                    if (v > mx) mx = v;
                }
                double den = 0.0, num = 0.0;
                for (int r = 0; r < KP; ++r) {
                    const int pos = g * KP + r;
                    const double e = std::exp((double) (lg[r] - mx));
                    den += e;
                    num += e * (double) h_ivg[(size_t) pos * 2 * ID + (size_t) c];
                }
                const float v = (den > 0.0) ? (float) (num / den) : 0.0f;
                out_row[c] = v;
                ss += (double) v * (double) v;
            }
            const float inv_rms = 1.0f / std::sqrt((float) (ss / (double) ID) + 1e-6f);
            for (int c = 0; c < ID; ++c) out_row[c] = out_row[c] * inv_rms * h_pn[c];
            const int nope = ID - ROT;
            const int half = ROT / 2;
            const float pos_f = (float) (g * KP);
            for (int p = 0; p < half; ++p) {
                const float ang = pos_f * std::exp((-2.0f * (float) p / (float) ROT) * rope_log_base);
                const float cs = std::cos(ang), sn = std::sin(ang);
                const float x0 = out_row[nope + 2 * p], x1 = out_row[nope + 2 * p + 1];
                out_row[nope + 2 * p]     = x0 * cs - x1 * sn;
                out_row[nope + 2 * p + 1] = x0 * sn + x1 * cs;
            }
        };

        bool all_ok = true;
        std::vector<float> sentinel((size_t) MAXP * ID, -777.0f);
        std::vector<float> out_dpos((size_t) MAXP * ID), out_eager((size_t) MAXP * ID);
        std::vector<float> cpu_row;
        for (int pos0 = 0; pos0 < KVCAP && all_ok; ++pos0) {
            for (int T = 1; T <= 8 && all_ok; ++T) {
                ops.copy(l_fast, d_p1, sentinel.data(), sentinel.size() * sizeof(float));
                ops.copy(l_fast, d_p2, sentinel.data(), sentinel.size() * sizeof(float));
                const int32_t p32 = pos0;
                ops.copy(l_fast, d_pos, &p32, sizeof(int32_t));

                q4a_hy4 ad{};
                ad.op            = q4_hy4_ix_pool;
                ad.T             = T;
                ad.ID            = ID;
                ad.ROT           = ROT;
                ad.KPOOL         = KP;
                ad.d_pos         = static_cast<const int32_t *>(d_pos);
                ad.kv_cap        = KVCAP;
                ad.eps           = 1e-6f;
                ad.rope_log_base = rope_log_base;
                ad.state         = static_cast<float *>(d_ivg);
                ad.state2        = static_cast<float *>(d_p1);
                ad.x             = static_cast<const float *>(d_ape);
                ad.w             = static_cast<const float *>(d_pn);
                ops.hy4_ext(l_fast, ad);

                const int g0 = pos0 / KP;
                const int g1 = std::min((pos0 + T) / KP, MAXP);
                if (g1 > g0) {
                    q4a_hy4 ae = ad;
                    ae.d_pos   = nullptr;
                    ae.g0      = g0;
                    ae.n_pools = g1 - g0;
                    ae.state2  = static_cast<float *>(d_p2);
                    ops.hy4_ext(l_fast, ae);
                }
                ops.sync(l_fast);
                ops.copy(l_fast, out_dpos.data(), d_p1, out_dpos.size() * sizeof(float));
                ops.copy(l_fast, out_eager.data(), d_p2, out_eager.size() * sizeof(float));
                ops.sync(l_fast);
                if (std::memcmp(out_dpos.data(), out_eager.data(), out_dpos.size() * sizeof(float)) != 0) {
                    all_ok = false;
                }
                for (int g = 0; g < MAXP && all_ok; ++g) {
                    if (g >= g0 && g < g1) {
                        cpu_ix_pool_group(g, cpu_row);
                        for (int i = 0; i < ID; ++i) {
                            const float got_v = out_dpos[(size_t) g * ID + (size_t) i];
                            if (!std::isfinite(got_v) || std::fabs(got_v - cpu_row[i]) > 1e-4f) all_ok = false;
                        }
                    } else {
                        for (int i = 0; i < ID; ++i) {
                            if (out_dpos[(size_t) g * ID + (size_t) i] != -777.0f) all_ok = false;
                        }
                    }
                }
            }
        }
        check(all_ok, "P0.3 Hy4 ix_pool wrap/bounds across pos0=0..15 x T=1..8 (incl. OOB kv_cap) with poison sentinels & CPU ref");

        ops.release(dev_idx, d_ivg, q4_mem::device);
        ops.release(dev_idx, d_ape, q4_mem::device);
        ops.release(dev_idx, d_pn, q4_mem::device);
        ops.release(dev_idx, d_p1, q4_mem::device);
        ops.release(dev_idx, d_p2, q4_mem::device);
        ops.release(dev_idx, d_pos, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 5d. P1.4: Full 6-width x 8-length repeatable Hy4 hc_post_norm sweep vs CPU scalar tree.
    // -------------------------------------------------------------------------
    {
        const int widths[6]  = {3072, 3076, 4092, 4095, 4096, 4100};
        const int lengths[8] = {1, 8, 15, 16, 17, 31, 32, 512};
        const int HC = 4;
        const int max_E = 4100, max_T = 512;
        void * dy   = ops.alloc(dev_idx, (size_t) max_T * max_E * sizeof(float), q4_mem::device);
        void * dp   = ops.alloc(dev_idx, (size_t) max_T * HC * sizeof(float), q4_mem::device);
        void * dw   = ops.alloc(dev_idx, (size_t) max_E * sizeof(float), q4_mem::device);
        void * dout = ops.alloc(dev_idx, (size_t) max_T * HC * max_E * sizeof(float), q4_mem::device);

        auto cpu_scalar_tree_ss = [](const float * row, int E) -> float {
            float sm[256] = {};
            for (int tid = 0; tid < 256; ++tid) {
                float ss = 0.0f;
                for (int i = tid; i < E; i += 256) {
                    const float v = row[i];
                    ss += v * v;
                }
                sm[tid] = ss;
            }
            for (int off = 128; off > 0; off >>= 1) {
                for (int tid = 0; tid < off; ++tid) sm[tid] += sm[tid + off];
            }
            return sm[0];
        };

        bool sweep_ok = true;
        Rng rng(0x50445566ull + (uint64_t) dev_idx);
        for (int E : widths) {
            std::vector<float> hw(E);
            for (int i = 0; i < E; ++i) hw[i] = 0.5f + 0.001f * (float) (i % 13);
            ops.copy(l_rep, dw, hw.data(), hw.size() * sizeof(float));
            for (int T_cur : lengths) {
                std::vector<float> hy((size_t) T_cur * E);
                std::vector<float> hp((size_t) T_cur * HC);
                std::vector<float> hbase((size_t) T_cur * HC * E, 0.25f);
                for (int t = 0; t < T_cur; ++t) {
                    if (t == 0 && E == 4096) {
                        std::fill(hy.begin(), hy.begin() + E, 0.0f);
                        hy[0] = 4096.0f;
                        for (int k = 1; k <= 15; ++k) hy[256 * k] = 1.0f;
                    } else {
                        for (int i = 0; i < E; ++i) hy[(size_t) t * E + i] = rng.uniform(-1.0f, 1.0f);
                    }
                    for (int s = 0; s < HC; ++s) hp[(size_t) t * HC + s] = 0.25f * (float) (s + 1);
                }
                ops.copy(l_rep, dy, hy.data(), hy.size() * sizeof(float));
                ops.copy(l_rep, dp, hp.data(), hp.size() * sizeof(float));
                ops.copy(l_rep, dout, hbase.data(), hbase.size() * sizeof(float));

                q4a_hy4 ha{};
                ha.op  = q4_hy4_hc_post_norm;
                ha.T   = T_cur;
                ha.E   = E;
                ha.HC  = HC;
                ha.eps = (E == 4096 && T_cur == 1) ? 0.0f : 1e-6f;
                ha.x   = static_cast<const float *>(dy);
                ha.x2  = static_cast<const float *>(dp);
                ha.w   = static_cast<const float *>(dw);
                ha.out = static_cast<float *>(dout);
                ops.hy4_ext(l_rep, ha);
                ops.sync(l_rep);

                std::vector<float> hout(hbase.size());
                ops.copy(l_rep, hout.data(), dout, hout.size() * sizeof(float));
                ops.sync(l_rep);

                // Verify first, middle, and last rows across ALL 4 HC streams against exact CPU scalar tree.
                const int check_rows[3] = {0, T_cur / 2, T_cur - 1};
                for (int rt : check_rows) {
                    const float ss = cpu_scalar_tree_ss(hy.data() + (size_t) rt * E, E);
                    const float rstd = 1.0f / std::sqrt(ss / (float) E + ha.eps);
                    for (int s = 0; s < HC; ++s) {
                        for (int idx : {0, 1, E / 2, E - 1}) {
                            const float yn = hy[(size_t) rt * E + idx] * rstd * hw[idx];
                            const float exp_v = 0.25f + hp[(size_t) rt * HC + s] * yn;
                            const float got_v = hout[((size_t) rt * HC + s) * E + idx];
                            if (E == 4096 && T_cur == 1 && rt == 0 && idx == 0) {
                                const float exact_4096 = 0.25f + hp[s] * (4096.0f * (1.0f / std::sqrt(16777216.0f / 4096.0f)) * hw[0]);
                                if (!std::isfinite(got_v) || std::memcmp(&got_v, &exact_4096, sizeof(float)) != 0) sweep_ok = false;
                            } else if (!std::isfinite(got_v) || std::fabs(got_v - exp_v) > 2e-5f) {
                                sweep_ok = false;
                            }
                        }
                    }
                }
                if (!sweep_ok) break;
            }
            if (!sweep_ok) break;
        }
        check(sweep_ok, "P1.4 Repeatable Hy4 hc_post_norm 6-width x 8-length sweep (48 configs) vs CPU scalar tree");

        ops.release(dev_idx, dy, q4_mem::device);
        ops.release(dev_idx, dp, q4_mem::device);
        ops.release(dev_idx, dw, q4_mem::device);
        ops.release(dev_idx, dout, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 5e. P1.6: Inkling split attn: non-positive denom, F32/F16/FP8, gated/ungated,
    //     explicit aux_out_floats truncation guard, and d_pos >= kv_cap counter reset.
    // -------------------------------------------------------------------------
    {
        const int T = 2, H = 4, KVH = 2, D = 128, DREL = 16, POS0 = 8, KVLEN = POS0 + T;
        Rng rng(0x50667788ull + (uint64_t) dev_idx);
        std::vector<float> hq((size_t) T * H * D), hk((size_t) KVLEN * KVH * D), hv((size_t) KVLEN * KVH * D);
        std::vector<uint16_t> hk16(hk.size()), hv16(hv.size());
        std::vector<uint8_t>  hk8(hk.size()), hv8(hv.size());
        std::vector<float> hr((size_t) T * H * DREL), hsinks((size_t) T * H), hgate((size_t) T * H * D);
        for (auto & v : hq) v = rng.uniform(-0.2f, 0.2f);
        for (size_t i = 0; i < hk.size(); ++i) {
            hk[i]   = rng.uniform(-0.2f, 0.2f);
            hv[i]   = rng.uniform(-0.2f, 0.2f);
            hk16[i] = f32_to_f16(hk[i]);
            hv16[i] = f32_to_f16(hv[i]);
            hk8[i]  = f32_to_fp8_e4m3(hk[i]);
            hv8[i]  = f32_to_fp8_e4m3(hv[i]);
        }
        for (auto & v : hr) v = rng.uniform(-0.1f, 0.1f);
        for (auto & v : hsinks) v = rng.uniform(-1.0f, 0.5f);
        for (auto & v : hgate) v = rng.uniform(-1.0f, 1.0f);

        const size_t split_base = 8u * (size_t) H * 8u * 130u;
        const size_t split_tail = 8u * (size_t) H + 32u + 24u * 64u;
        void * dq    = ops.alloc(dev_idx, hq.size() * sizeof(float), q4_mem::device);
        void * dk    = ops.alloc(dev_idx, hk.size() * sizeof(float), q4_mem::device);
        void * dv    = ops.alloc(dev_idx, hv.size() * sizeof(float), q4_mem::device);
        void * dr    = ops.alloc(dev_idx, hr.size() * sizeof(float), q4_mem::device);
        void * ds    = ops.alloc(dev_idx, hsinks.size() * sizeof(float), q4_mem::device);
        void * dg    = ops.alloc(dev_idx, hgate.size() * sizeof(float), q4_mem::device);
        void * do1   = ops.alloc(dev_idx, hq.size() * sizeof(float), q4_mem::device);
        void * do2   = ops.alloc(dev_idx, hq.size() * sizeof(float), q4_mem::device);
        void * daux  = ops.alloc(dev_idx, (split_base + split_tail) * sizeof(float), q4_mem::device);
        void * dpos  = ops.alloc(dev_idx, sizeof(int32_t), q4_mem::device);
        ops.fill(l_fast, daux, 0, (split_base + split_tail) * sizeof(float));
        ops.copy(l_fast, dq, hq.data(), hq.size() * sizeof(float));
        ops.copy(l_fast, dr, hr.data(), hr.size() * sizeof(float));
        ops.copy(l_fast, ds, hsinks.data(), hsinks.size() * sizeof(float));
        ops.copy(l_fast, dg, hgate.data(), hgate.size() * sizeof(float));

        bool fmt_ok = true;
        for (int fmt : {0, 1, 2}) {
            if (fmt == 0) {
                ops.copy(l_fast, dk, hk.data(), hk.size() * sizeof(float));
                ops.copy(l_fast, dv, hv.data(), hv.size() * sizeof(float));
            } else if (fmt == 1) {
                ops.copy(l_fast, dk, hk16.data(), hk16.size() * sizeof(uint16_t));
                ops.copy(l_fast, dv, hv16.data(), hv16.size() * sizeof(uint16_t));
            } else {
                // Pack valid MXFP8 (33 bytes per 32 values: UE8M0=127 scale + 32 E4M3 bytes).
                std::vector<uint8_t> mxfp8_k((size_t) KVLEN * KVH * 4u * 33u, 0u);
                std::vector<uint8_t> mxfp8_v((size_t) KVLEN * KVH * 4u * 33u, 0u);
                for (size_t blk = 0; blk < (size_t) KVLEN * KVH * 4u; ++blk) {
                    mxfp8_k[blk * 33u] = 127u;
                    mxfp8_v[blk * 33u] = 127u;
                    for (size_t j = 0; j < 32u; ++j) {
                        mxfp8_k[blk * 33u + 1u + j] = hk8[blk * 32u + j];
                        mxfp8_v[blk * 33u + 1u + j] = hv8[blk * 32u + j];
                    }
                }
                ops.copy(l_fast, dk, mxfp8_k.data(), mxfp8_k.size());
                ops.copy(l_fast, dv, mxfp8_v.data(), mxfp8_v.size());
            }
            for (int use_gate : {0, 1}) {
                q4a_ik2 at{};
                at.op             = q4_ik2_attn;
                at.T              = T;
                at.H              = H;
                at.KVH            = KVH;
                at.D              = D;
                at.d_rel          = DREL;
                at.pos0           = POS0;
                at.kv_cap         = KVLEN;
                at.kv_fmt         = fmt;
                at.fast_moe       = 1;
                at.add_mode       = 1;
                at.q              = static_cast<const float *>(dq);
                at.k              = static_cast<const float *>(dk);
                at.v              = static_cast<const float *>(dv);
                at.r              = static_cast<const float *>(dr);
                at.sinks          = static_cast<const float *>(ds);
                at.gate           = use_gate ? static_cast<const float *>(dg) : nullptr;
                at.aux_out        = daux;
                at.aux_out_floats = split_base + split_tail;
                at.out            = static_cast<float *>(do1);
                q4g_ik2_attn_reset_counts();
                ops.ik2_ext(l_fast, at);
                const q4g_ik2_attn_counts c_fused = q4g_ik2_attn_get_counts();
                if (is_rdna32 && c_fused.split_fused != 1u) fmt_ok = false;

                // Compare against BOTH split_2pass (add_mode=0) AND true unsplit ordinary (aux_out=nullptr)!
                at.add_mode = 0;
                at.out      = static_cast<float *>(do2);
                q4g_ik2_attn_reset_counts();
                ops.ik2_ext(l_fast, at);
                const q4g_ik2_attn_counts c_2p = q4g_ik2_attn_get_counts();
                if (c_2p.split_2pass != 1u) fmt_ok = false;
                ops.sync(l_fast);

                std::vector<float> ho1(hq.size()), ho2(hq.size()), ho_ord(hq.size());
                ops.copy(l_fast, ho1.data(), do1, ho1.size() * sizeof(float));
                ops.copy(l_fast, ho2.data(), do2, ho2.size() * sizeof(float));

                q4a_ik2 at_ord = at;
                at_ord.aux_out        = nullptr;
                at_ord.aux_out_floats = 0u;
                at_ord.out            = static_cast<float *>(do2);
                q4g_ik2_attn_reset_counts();
                ops.ik2_ext(l_fast, at_ord);
                const q4g_ik2_attn_counts c_ord = q4g_ik2_attn_get_counts();
                if (c_ord.ordinary != 1u) fmt_ok = false;
                ops.sync(l_fast);
                ops.copy(l_fast, ho_ord.data(), do2, ho_ord.size() * sizeof(float));
                ops.sync(l_fast);

                const Metrics mat  = compare(ho1, ho2, (size_t) T * H * D);
                const Metrics mord = compare(ho1, ho_ord, (size_t) T * H * D);
                if (mat.non_fin != 0 || mat.max_abs > 1e-5 || mord.non_fin != 0 || mord.max_abs > 1e-5) fmt_ok = false;
            }
        }

        // Forced non-positive denominator (-Inf sinks + OOB d_pos) + observable fused dispatch counter
        // + split_done counter readback == 0u + numerical comparison on subsequent valid fused call
        // + genuine short-scratch (split_base - 1) OOB d_pos!
        bool nonpos_denom_ok = true;
        {
            std::vector<float> h_neg_sinks((size_t) T * H, -std::numeric_limits<float>::infinity());
            ops.copy(l_fast, ds, h_neg_sinks.data(), h_neg_sinks.size() * sizeof(float));
            ops.copy(l_fast, dk, hk.data(), hk.size() * sizeof(float));
            ops.copy(l_fast, dv, hv.data(), hv.size() * sizeof(float));
            q4a_ik2 at{};
            at.op = q4_ik2_attn; at.T = 1; at.H = H; at.KVH = KVH; at.D = D; at.d_rel = DREL;
            at.pos0 = 0; at.kv_cap = KVLEN; at.kv_fmt = 0; at.window = 1;
            at.fast_moe = 1; at.add_mode = 1;
            at.q = static_cast<const float *>(dq); at.k = static_cast<const float *>(dk); at.v = static_cast<const float *>(dv);
            at.r = static_cast<const float *>(dr); at.sinks = static_cast<const float *>(ds); at.gate = nullptr;
            at.aux_out = daux; at.aux_out_floats = split_base + split_tail; at.out = static_cast<float *>(do1);
            const int32_t oob_pos = KVLEN + 10;
            ops.copy(l_fast, dpos, &oob_pos, sizeof(int32_t));
            at.d_pos = static_cast<const int32_t *>(dpos);
            q4g_ik2_attn_reset_counts();
            ops.ik2_ext(l_fast, at);
            const q4g_ik2_attn_counts c_oob = q4g_ik2_attn_get_counts();
            if (is_rdna32 && c_oob.split_fused != 1u) nonpos_denom_ok = false;
            ops.sync(l_fast);
            std::vector<float> ho_oob((size_t) H * D, -99.0f);
            ops.copy(l_fast, ho_oob.data(), do1, ho_oob.size() * sizeof(float));
            std::vector<uint32_t> done_rb((size_t) H, 99u);
            ops.copy(l_fast, done_rb.data(), static_cast<float *>(daux) + split_base, done_rb.size() * sizeof(uint32_t));
            ops.sync(l_fast);
            for (float v : ho_oob) {
                if (!std::isfinite(v) || v != 0.0f) nonpos_denom_ok = false;
            }
            for (uint32_t c : done_rb) {
                if (c != 0u) nonpos_denom_ok = false;
            }
            // Genuine unsplit short-scratch path (aux_out_floats = split_base - 1) with OOB d_pos & -Inf sinks!
            q4a_ik2 at_short = at;
            at_short.aux_out_floats = split_base - 1u;
            at_short.out = static_cast<float *>(do2);
            ops.copy(l_fast, do2, std::vector<float>((size_t) H * D, -77.0f).data(), (size_t) H * D * sizeof(float));
            ops.ik2_ext(l_fast, at_short);
            ops.sync(l_fast);
            std::vector<float> ho_short((size_t) H * D, -99.0f);
            ops.copy(l_fast, ho_short.data(), do2, ho_short.size() * sizeof(float));
            ops.sync(l_fast);
            for (float v : ho_short) {
                if (!std::isfinite(v) || v != 0.0f) nonpos_denom_ok = false;
            }
            // Also verify short-scratch OOB d_pos with finite sinks produces finite 0.0f (no OOB KV reads!).
            ops.copy(l_fast, ds, hsinks.data(), hsinks.size() * sizeof(float));
            ops.copy(l_fast, do2, std::vector<float>((size_t) H * D, -55.0f).data(), (size_t) H * D * sizeof(float));
            ops.ik2_ext(l_fast, at_short);
            ops.sync(l_fast);
            ops.copy(l_fast, ho_short.data(), do2, ho_short.size() * sizeof(float));
            ops.sync(l_fast);
            for (float v : ho_short) {
                if (!std::isfinite(v) || v != 0.0f) nonpos_denom_ok = false;
            }
            // Subsequent valid fused call MUST match unsplit reference numerically!
            const int32_t ok_pos = POS0;
            ops.copy(l_fast, dpos, &ok_pos, sizeof(int32_t));
            at.window = 0;
            ops.ik2_ext(l_fast, at);
            q4a_ik2 at_ref = at;
            at_ref.add_mode = 0;
            at_ref.aux_out  = nullptr;
            at_ref.aux_out_floats = 0u;
            at_ref.out      = static_cast<float *>(do2);
            ops.ik2_ext(l_fast, at_ref);
            ops.sync(l_fast);
            std::vector<float> ho_valid((size_t) H * D), ho_ref((size_t) H * D);
            ops.copy(l_fast, ho_valid.data(), do1, ho_valid.size() * sizeof(float));
            ops.copy(l_fast, ho_ref.data(), do2, ho_ref.size() * sizeof(float));
            ops.sync(l_fast);
            const Metrics mv = compare(ho_valid, ho_ref, (size_t) H * D);
            if (mv.non_fin != 0 || mv.max_abs > 1e-5 || mv.cos < 0.99999) nonpos_denom_ok = false;

            // P1.6: d_pos != nullptr with kv_cap <= 0 MUST throw cleanly!
            bool dpos_no_cap_rejected = false;
            q4a_ik2 at_nocap = at;
            at_nocap.kv_cap = 0;
            try { ops.ik2_ext(l_fast, at_nocap); } catch (...) { dpos_no_cap_rejected = true; }
            if (!dpos_no_cap_rejected) nonpos_denom_ok = false;
        }

        // Short aux_out_floats (< split_base + 8*H) must NOT write into the tail sentinel!
        bool short_aux_ok = true;
        {
            const uint32_t poison_u32 = 0x5a5aa5a5u;
            std::vector<uint32_t> tail_poison(split_tail, poison_u32);
            ops.copy(l_fast, static_cast<float *>(daux) + split_base, tail_poison.data(), split_tail * sizeof(uint32_t));
            q4a_ik2 at{};
            at.op = q4_ik2_attn; at.T = T; at.H = H; at.KVH = KVH; at.D = D; at.d_rel = DREL;
            at.pos0 = POS0; at.kv_cap = KVLEN; at.kv_fmt = 0; at.fast_moe = 1; at.add_mode = 1;
            at.q = static_cast<const float *>(dq); at.k = static_cast<const float *>(dk); at.v = static_cast<const float *>(dv);
            at.r = static_cast<const float *>(dr); at.sinks = static_cast<const float *>(ds); at.gate = nullptr;
            at.aux_out = daux;
            at.aux_out_floats = split_base;  // strictly smaller than split_base + 8*H!
            at.out = static_cast<float *>(do1);
            ops.ik2_ext(l_fast, at);
            ops.sync(l_fast);
            std::vector<uint32_t> tail_after(split_tail, 0u);
            ops.copy(l_fast, tail_after.data(), static_cast<float *>(daux) + split_base, split_tail * sizeof(uint32_t));
            ops.sync(l_fast);
            if (tail_after != tail_poison) short_aux_ok = false;
        }

        // KVH > H throws cleanly.
        bool bad_kvh_rejected = false;
        {
            q4a_ik2 at{};
            at.op = q4_ik2_attn; at.T = 1; at.H = H; at.KVH = H + 1; at.D = D; at.d_rel = DREL;
            at.pos0 = POS0; at.kv_cap = KVLEN;
            at.q = static_cast<const float *>(dq); at.k = static_cast<const float *>(dk); at.v = static_cast<const float *>(dv);
            at.r = static_cast<const float *>(dr); at.sinks = static_cast<const float *>(ds); at.out = static_cast<float *>(do1);
            try { ops.ik2_ext(l_fast, at); } catch (...) { bad_kvh_rejected = true; }
        }

        // P1.6 T=16 long-prefill guards on BOTH RDNA WMMA (kv_fmt=0/1, l_fast) and PF4 (l_rep fast_moe=1 + kv_fmt=2)!
        bool t16_guards_ok = true;
        {
            const int TL = 16, KVC = 20;
            std::vector<float> hq16((size_t) TL * H * D), hk16_f((size_t) KVC * KVH * D), hv16_f((size_t) KVC * KVH * D);
            std::vector<float> hr16((size_t) TL * H * DREL), hs16_fin((size_t) TL * H, 0.25f);
            std::vector<float> hs16_ninf((size_t) TL * H, -std::numeric_limits<float>::infinity());
            for (auto & v : hq16)   v = rng.uniform(-0.2f, 0.2f);
            for (auto & v : hk16_f) v = rng.uniform(-0.2f, 0.2f);
            for (auto & v : hv16_f) v = rng.uniform(-0.2f, 0.2f);
            for (auto & v : hr16)   v = rng.uniform(-0.1f, 0.1f);

            void * dq16  = ops.alloc(dev_idx, hq16.size() * sizeof(float), q4_mem::device);
            void * dk16  = ops.alloc(dev_idx, hk16_f.size() * sizeof(float), q4_mem::device);
            void * dv16  = ops.alloc(dev_idx, hv16_f.size() * sizeof(float), q4_mem::device);
            void * dr16  = ops.alloc(dev_idx, hr16.size() * sizeof(float), q4_mem::device);
            void * ds16  = ops.alloc(dev_idx, hs16_fin.size() * sizeof(float), q4_mem::device);
            void * do16  = ops.alloc(dev_idx, hq16.size() * sizeof(float), q4_mem::device);
            void * dr_o  = ops.alloc(dev_idx, hq16.size() * sizeof(float), q4_mem::device);
            ops.copy(l_fast, dq16, hq16.data(), hq16.size() * sizeof(float));
            ops.copy(l_fast, dk16, hk16_f.data(), hk16_f.size() * sizeof(float));
            ops.copy(l_fast, dv16, hv16_f.data(), hv16_f.size() * sizeof(float));
            ops.copy(l_fast, dr16, hr16.data(), hr16.size() * sizeof(float));

            // branch 0: RDNA WMMA (l_fast, kv_fmt=0 on RDNA32); branch 1: PF4 (l_rep + fast_moe=1, kv_fmt=0)
            for (int br = 0; br < 2 && t16_guards_ok; ++br) {
                const bool want_wmma = (br == 0 && is_rdna32);
                const q4_launch & l_br = (br == 0) ? l_fast : l_rep;
                q4a_ik2 a16{};
                a16.op = q4_ik2_attn; a16.T = TL; a16.H = H; a16.KVH = KVH; a16.D = D; a16.d_rel = DREL;
                a16.kv_cap = KVC; a16.kv_fmt = 0; a16.fast_moe = 1;
                a16.q = static_cast<const float *>(dq16); a16.k = static_cast<const float *>(dk16);
                a16.v = static_cast<const float *>(dv16); a16.r = static_cast<const float *>(dr16);
                a16.sinks = static_cast<const float *>(ds16); a16.d_pos = static_cast<const int32_t *>(dpos);
                a16.out = static_cast<float *>(do16);

                // (a) Valid d_pos = KVC - TL (=4) with disabled -Inf sinks: must match unsplit ordinary (no NaN!).
                ops.copy(l_br, ds16, hs16_ninf.data(), hs16_ninf.size() * sizeof(float));
                const int32_t p_ok = KVC - TL;
                ops.copy(l_br, dpos, &p_ok, sizeof(int32_t));
                q4g_ik2_attn_reset_counts();
                ops.ik2_ext(l_br, a16);
                const q4g_ik2_attn_counts c_br = q4g_ik2_attn_get_counts();
                if (want_wmma ? (c_br.wmma_rdna != 1u) : (c_br.pf4 != 1u)) t16_guards_ok = false;

                q4a_ik2 a_ord = a16;
                a_ord.fast_moe = 0;
                a_ord.out = static_cast<float *>(dr_o);
                q4g_ik2_attn_reset_counts();
                ops.ik2_ext(l_rep, a_ord);
                if (q4g_ik2_attn_get_counts().ordinary != 1u) t16_guards_ok = false;
                ops.sync(l_br);
                std::vector<float> ho(hq16.size()), hr_v(hq16.size());
                ops.copy(l_br, ho.data(), do16, ho.size() * sizeof(float));
                ops.copy(l_br, hr_v.data(), dr_o, hr_v.size() * sizeof(float));
                ops.sync(l_br);
                const Metrics m16 = compare(ho, hr_v, (size_t) TL * H * D);
                if (m16.non_fin != 0 || m16.max_abs > 5e-3 || m16.cos < 0.999) t16_guards_ok = false;

                // (b) OOB & negative d_pos: KVC - 1 (interval [KVC-1, KVC+15) > KVC!), KVC, and -1 -> MUST zero all poisoned outputs!
                ops.copy(l_br, ds16, hs16_fin.data(), hs16_fin.size() * sizeof(float));
                const std::vector<float> poison16(hq16.size(), -88.0f);
                for (int32_t bad_p : {KVC - 1, KVC, -1}) {
                    ops.copy(l_br, dpos, &bad_p, sizeof(int32_t));
                    ops.copy(l_br, do16, poison16.data(), poison16.size() * sizeof(float));
                    q4g_ik2_attn_reset_counts();
                    ops.ik2_ext(l_br, a16);
                    const q4g_ik2_attn_counts cb = q4g_ik2_attn_get_counts();
                    if (want_wmma ? (cb.wmma_rdna != 1u) : (cb.pf4 != 1u)) t16_guards_ok = false;
                    ops.sync(l_br);
                    ops.copy(l_br, ho.data(), do16, ho.size() * sizeof(float));
                    ops.sync(l_br);
                    for (float v : ho) {
                        if (!std::isfinite(v) || v != 0.0f) { t16_guards_ok = false; break; }
                    }
                }

                // (c) Empty row (window=1 + d_pos=KVC + -Inf sinks) -> finite 0.0f!
                ops.copy(l_br, ds16, hs16_ninf.data(), hs16_ninf.size() * sizeof(float));
                const int32_t p_emp = KVC;
                ops.copy(l_br, dpos, &p_emp, sizeof(int32_t));
                ops.copy(l_br, do16, poison16.data(), poison16.size() * sizeof(float));
                a16.window = 1;
                ops.ik2_ext(l_br, a16);
                ops.sync(l_br);
                ops.copy(l_br, ho.data(), do16, ho.size() * sizeof(float));
                ops.sync(l_br);
                for (float v : ho) {
                    if (!std::isfinite(v) || v != 0.0f) { t16_guards_ok = false; break; }
                }
            }

            // (d) P1.6: Partly invalid intervals (T=16, kv_cap=20, start=5 AND T=65, kv_cap=70, start=6)
            //     and REAL empty-window / all-masked normalization on a VALID interval (start=0, rel_proj=-Inf, sink=-Inf)
            //     MUST agree identically (all finite 0.0f) across ordinary (fast_moe=0), WMMA, and PF4!
            for (const std::pair<int, int> & shp : std::vector<std::pair<int, int>>{{16, 20}, {65, 70}}) {
                const int TP = shp.first, KVP = shp.second, START_BAD = KVP - TP + 1;
                const int HP = 1, KVHP = 1;
                const size_t qn = (size_t) TP * (size_t) HP * (size_t) D;
                const size_t kn = (size_t) KVP * (size_t) KVHP * (size_t) D;
                const size_t rn = (size_t) TP * (size_t) HP * (size_t) DREL;
                const size_t sn = (size_t) TP * (size_t) HP;
                const size_t rpn = (size_t) KVP * (size_t) DREL;
                std::vector<float> hz_q(qn, 0.0f), hz_k(kn, 0.0f), hu_v(kn, 1.0f), hz_r(rn, 0.0f);
                std::vector<float> hu_r(rn, 1.0f), hn_rp(rpn, -std::numeric_limits<float>::infinity());
                std::vector<float> hn_s(sn, -std::numeric_limits<float>::infinity()), hpois(qn, -77.0f);

                void * p_dq  = ops.alloc(dev_idx, qn * sizeof(float), q4_mem::device);
                void * p_dk  = ops.alloc(dev_idx, kn * sizeof(float), q4_mem::device);
                void * p_dv  = ops.alloc(dev_idx, kn * sizeof(float), q4_mem::device);
                void * p_dr  = ops.alloc(dev_idx, rn * sizeof(float), q4_mem::device);
                void * p_drp = ops.alloc(dev_idx, rpn * sizeof(float), q4_mem::device);
                void * p_ds  = ops.alloc(dev_idx, sn * sizeof(float), q4_mem::device);
                void * p_do  = ops.alloc(dev_idx, qn * sizeof(float), q4_mem::device);
                ops.copy(l_fast, p_dq, hz_q.data(), qn * sizeof(float));
                ops.copy(l_fast, p_dk, hz_k.data(), kn * sizeof(float));
                ops.copy(l_fast, p_dv, hu_v.data(), kn * sizeof(float));
                ops.copy(l_fast, p_ds, hn_s.data(), sn * sizeof(float));
                ops.copy(l_fast, p_drp, hn_rp.data(), rpn * sizeof(float));

                q4a_ik2 ap{};
                ap.op = q4_ik2_attn; ap.T = TP; ap.H = HP; ap.KVH = KVHP; ap.D = D; ap.d_rel = DREL;
                ap.kv_cap = KVP; ap.kv_fmt = 0; ap.window = 1;
                ap.q = static_cast<const float *>(p_dq); ap.k = static_cast<const float *>(p_dk);
                ap.v = static_cast<const float *>(p_dv); ap.r = static_cast<const float *>(p_dr);
                ap.sinks = static_cast<const float *>(p_ds); ap.d_pos = static_cast<const int32_t *>(dpos);
                ap.out = static_cast<float *>(p_do);

                // (d1) Partly invalid interval: start = kv_cap - T + 1 (rows 0..T-2 valid, last row exceeds kv_cap!)
                ops.copy(l_fast, p_dr, hz_r.data(), rn * sizeof(float));
                ops.copy(l_fast, dpos, &START_BAD, sizeof(int32_t));
                std::vector<float> o_ord(qn), o_wmma(qn), o_pf4(qn);
                for (int route = 0; route < 3; ++route) {
                    const q4_launch & lr = (route == 1) ? l_fast : l_rep;
                    ap.fast_moe = (route == 0) ? 0 : 1;
                    ops.copy(lr, p_do, hpois.data(), qn * sizeof(float));
                    q4g_ik2_attn_reset_counts();
                    ops.ik2_ext(lr, ap);
                    const q4g_ik2_attn_counts cc = q4g_ik2_attn_get_counts();
                    if (route == 0 && cc.ordinary != 1u) t16_guards_ok = false;
                    if (route == 1 && (is_rdna32 ? (cc.wmma_rdna != 1u) : (cc.pf4 != 1u))) t16_guards_ok = false;
                    if (route == 2 && cc.pf4 != 1u) t16_guards_ok = false;
                    ops.sync(lr);
                    auto & dst = (route == 0) ? o_ord : (route == 1 ? o_wmma : o_pf4);
                    ops.copy(lr, dst.data(), p_do, qn * sizeof(float));
                    ops.sync(lr);
                    for (float v : dst) {
                        if (!std::isfinite(v) || v != 0.0f) { t16_guards_ok = false; break; }
                    }
                }
                if (o_ord != o_wmma || o_ord != o_pf4) t16_guards_ok = false;

                // (d2) Real all-masked / empty-window normalization on VALID interval (start=0, rel_proj=-Inf, sink=-Inf)
                if (TP == 16) {
                    const int32_t p_zero = 0;
                    ops.copy(l_fast, p_dr, hu_r.data(), rn * sizeof(float));
                    ops.copy(l_fast, dpos, &p_zero, sizeof(int32_t));
                    ap.extent   = KVP;
                    ap.rel_proj = static_cast<const float *>(p_drp);
                    for (int route = 0; route < 3; ++route) {
                        const q4_launch & lr = (route == 1) ? l_fast : l_rep;
                        ap.fast_moe = (route == 0) ? 0 : 1;
                        ops.copy(lr, p_do, hpois.data(), qn * sizeof(float));
                        ops.ik2_ext(lr, ap);
                        ops.sync(lr);
                        std::vector<float> got_m(qn);
                        ops.copy(lr, got_m.data(), p_do, qn * sizeof(float));
                        ops.sync(lr);
                        for (float v : got_m) {
                            if (!std::isfinite(v) || v != 0.0f) { t16_guards_ok = false; break; }
                        }
                    }
                    // Also check empty sel_pos on generic fallback (T=1, sel_count=1, sel_pos={-1}, valid start=0)
                    const int32_t bad_sel = -1;
                    void * p_dsel = ops.alloc(dev_idx, sizeof(int32_t), q4_mem::device);
                    ops.copy(l_rep, p_dsel, &bad_sel, sizeof(int32_t));
                    q4a_ik2 ag = ap;
                    ag.T = 1; ag.fast_moe = 0; ag.rel_proj = nullptr; ag.extent = 0;
                    ag.sel_count = 1; ag.sel_pos = static_cast<const int32_t *>(p_dsel);
                    ops.copy(l_rep, p_do, hpois.data(), (size_t) D * sizeof(float));
                    ops.ik2_ext(l_rep, ag);
                    ops.sync(l_rep);
                    std::vector<float> got_g(D);
                    ops.copy(l_rep, got_g.data(), p_do, (size_t) D * sizeof(float));
                    ops.sync(l_rep);
                    for (float v : got_g) {
                        if (!std::isfinite(v) || v != 0.0f) { t16_guards_ok = false; break; }
                    }
                    ops.release(dev_idx, p_dsel, q4_mem::device);
                }
                ops.release(dev_idx, p_dq, q4_mem::device);
                ops.release(dev_idx, p_dk, q4_mem::device);
                ops.release(dev_idx, p_dv, q4_mem::device);
                ops.release(dev_idx, p_dr, q4_mem::device);
                ops.release(dev_idx, p_drp, q4_mem::device);
                ops.release(dev_idx, p_ds, q4_mem::device);
                ops.release(dev_idx, p_do, q4_mem::device);
            }

            // (e) N1.5: Short split controls (T = 4 <= 8, D = 128, aux_out) covering BOTH split_fused
            //     (add_mode=1 on RDNA) AND split_2pass (add_mode=0) with route counters, valid adjacent
            //     neighbor parity vs ordinary, partly invalid interval (T=4, kv_cap=6, start=3), and
            //     all-masked/empty-window finite 0.0f!
            {
                const int TS = 4, KVS = 6, HS = H, KVHS = KVH;
                const size_t qn_s = (size_t) TS * (size_t) HS * (size_t) D;
                const size_t kn_s = (size_t) KVS * (size_t) KVHS * (size_t) D;
                const size_t rn_s = (size_t) TS * (size_t) HS * (size_t) DREL;
                const size_t sn_s = (size_t) TS * (size_t) HS;
                const size_t rpn_s = (size_t) KVS * (size_t) DREL;
                std::vector<float> hqs(qn_s), hks(kn_s), hvs(kn_s), hrs(rn_s), hss(sn_s, 0.25f);
                std::vector<float> hss_ninf(sn_s, -std::numeric_limits<float>::infinity());
                std::vector<float> hrp_ninf(rpn_s, -std::numeric_limits<float>::infinity());
                std::vector<float> hpois_s(qn_s, -66.0f);
                for (auto & v : hqs) v = rng.uniform(-0.25f, 0.25f);
                for (auto & v : hks) v = rng.uniform(-0.25f, 0.25f);
                for (auto & v : hvs) v = rng.uniform(-0.25f, 0.25f);
                for (auto & v : hrs) v = rng.uniform(-0.1f, 0.1f);
                void * s_dq  = ops.alloc(dev_idx, qn_s * sizeof(float), q4_mem::device);
                void * s_dk  = ops.alloc(dev_idx, kn_s * sizeof(float), q4_mem::device);
                void * s_dv  = ops.alloc(dev_idx, kn_s * sizeof(float), q4_mem::device);
                void * s_dr  = ops.alloc(dev_idx, rn_s * sizeof(float), q4_mem::device);
                void * s_drp = ops.alloc(dev_idx, rpn_s * sizeof(float), q4_mem::device);
                void * s_ds  = ops.alloc(dev_idx, sn_s * sizeof(float), q4_mem::device);
                void * s_do  = ops.alloc(dev_idx, qn_s * sizeof(float), q4_mem::device);
                void * s_ref = ops.alloc(dev_idx, qn_s * sizeof(float), q4_mem::device);
                ops.copy(l_fast, s_dq, hqs.data(), qn_s * sizeof(float));
                ops.copy(l_fast, s_dk, hks.data(), kn_s * sizeof(float));
                ops.copy(l_fast, s_dv, hvs.data(), kn_s * sizeof(float));
                ops.copy(l_fast, s_dr, hrs.data(), rn_s * sizeof(float));
                ops.copy(l_fast, s_drp, hrp_ninf.data(), rpn_s * sizeof(float));
                ops.copy(l_fast, s_ds, hss.data(), sn_s * sizeof(float));

                q4a_ik2 sp{};
                sp.op = q4_ik2_attn; sp.T = TS; sp.H = HS; sp.KVH = KVHS; sp.D = D; sp.d_rel = DREL;
                sp.kv_cap = KVS; sp.kv_fmt = 0; sp.window = 0;
                sp.q = static_cast<const float *>(s_dq); sp.k = static_cast<const float *>(s_dk);
                sp.v = static_cast<const float *>(s_dv); sp.r = static_cast<const float *>(s_dr);
                sp.sinks = static_cast<const float *>(s_ds); sp.d_pos = static_cast<const int32_t *>(dpos);
                sp.aux_out = daux; sp.aux_out_floats = split_base + split_tail;
                sp.out = static_cast<float *>(s_do);

                // (e1) Valid adjacent boundary start = KVS - TS (= 2): split_fused & split_2pass match ordinary!
                const int32_t p_adj = KVS - TS;
                ops.copy(l_fast, dpos, &p_adj, sizeof(int32_t));
                q4a_ik2 sp_ord = sp; sp_ord.fast_moe = 0; sp_ord.aux_out = nullptr; sp_ord.aux_out_floats = 0u;
                sp_ord.out = static_cast<float *>(s_ref);
                q4g_ik2_attn_reset_counts();
                ops.ik2_ext(l_rep, sp_ord);
                if (q4g_ik2_attn_get_counts().ordinary != 1u) t16_guards_ok = false;
                ops.sync(l_rep);
                std::vector<float> h_sref(qn_s);
                ops.copy(l_rep, h_sref.data(), s_ref, qn_s * sizeof(float));
                ops.sync(l_rep);

                ops.fill(l_fast, daux, 0, (split_base + split_tail) * sizeof(float));
                std::vector<float> hrs_pos(rn_s, 1.0f);
                for (int mode = 0; mode < 2; ++mode) {
                    sp.fast_moe = 1;
                    sp.add_mode = (mode == 0) ? 1 : 0;  // 0 -> split_fused (on RDNA), 1 -> split_2pass
                    ops.copy(l_fast, s_dr, hrs.data(), rn_s * sizeof(float));
                    ops.copy(l_fast, s_ds, hss.data(), sn_s * sizeof(float));
                    ops.copy(l_fast, dpos, &p_adj, sizeof(int32_t));
                    ops.copy(l_fast, s_do, hpois_s.data(), qn_s * sizeof(float));
                    q4g_ik2_attn_reset_counts();
                    ops.ik2_ext(l_fast, sp);
                    const q4g_ik2_attn_counts cs = q4g_ik2_attn_get_counts();
                    if (mode == 0 && (is_rdna32 ? (cs.split_fused != 1u) : (cs.split_2pass != 1u))) {
                        std::printf("    [5e split diag] mode=0 cnt fused=%" PRIu64 " 2pass=%" PRIu64 " ord=%" PRIu64 "\n",
                                    cs.split_fused, cs.split_2pass, cs.ordinary);
                        t16_guards_ok = false;
                    }
                    if (mode == 1 && cs.split_2pass != 1u) {
                        std::printf("    [5e split diag] mode=1 cnt fused=%" PRIu64 " 2pass=%" PRIu64 " ord=%" PRIu64 "\n",
                                    cs.split_fused, cs.split_2pass, cs.ordinary);
                        t16_guards_ok = false;
                    }
                    ops.sync(l_fast);
                    std::vector<float> h_sgot(qn_s);
                    ops.copy(l_fast, h_sgot.data(), s_do, qn_s * sizeof(float));
                    ops.sync(l_fast);
                    const Metrics ms = compare(h_sgot, h_sref, qn_s);
                    if (ms.non_fin != 0 || ms.max_abs > 5e-4 || ms.cos < 0.9999) {
                        std::printf("    [5e split diag] mode=%d parity nf=%d max_abs=%.4e cos=%.6f\n",
                                    mode, ms.non_fin, ms.max_abs, ms.cos);
                        t16_guards_ok = false;
                    }

                    // (e2) Partly invalid interval: start = KVS - TS + 1 (= 3) -> ALL rows zeroed finite 0.0f!
                    const int32_t p_bad = KVS - TS + 1;
                    ops.copy(l_fast, dpos, &p_bad, sizeof(int32_t));
                    ops.copy(l_fast, s_do, hpois_s.data(), qn_s * sizeof(float));
                    ops.ik2_ext(l_fast, sp);
                    ops.sync(l_fast);
                    ops.copy(l_fast, h_sgot.data(), s_do, qn_s * sizeof(float));
                    ops.sync(l_fast);
                    for (float v : h_sgot) {
                        if (!std::isfinite(v) || v != 0.0f) {
                            std::printf("    [5e split diag] mode=%d e2 bad val=%g\n", mode, v);
                            t16_guards_ok = false;
                            break;
                        }
                    }

                    // (e3) All-masked / empty-window on valid start = 0 with positive r, -Inf sinks & rel_proj -> finite 0.0f!
                    const int32_t p_z = 0;
                    ops.copy(l_fast, dpos, &p_z, sizeof(int32_t));
                    ops.copy(l_fast, s_dr, hrs_pos.data(), rn_s * sizeof(float));
                    ops.copy(l_fast, s_ds, hss_ninf.data(), sn_s * sizeof(float));
                    ops.copy(l_fast, s_do, hpois_s.data(), qn_s * sizeof(float));
                    q4a_ik2 sp_m = sp; sp_m.window = 1; sp_m.extent = KVS; sp_m.rel_proj = static_cast<const float *>(s_drp);
                    ops.ik2_ext(l_fast, sp_m);
                    ops.sync(l_fast);
                    ops.copy(l_fast, h_sgot.data(), s_do, qn_s * sizeof(float));
                    ops.sync(l_fast);
                    for (float v : h_sgot) {
                        if (!std::isfinite(v) || v != 0.0f) {
                            std::printf("    [5e split diag] mode=%d e3 bad val=%g\n", mode, v);
                            t16_guards_ok = false;
                            break;
                        }
                    }
                }
                ops.release(dev_idx, s_dq, q4_mem::device);
                ops.release(dev_idx, s_dk, q4_mem::device);
                ops.release(dev_idx, s_dv, q4_mem::device);
                ops.release(dev_idx, s_dr, q4_mem::device);
                ops.release(dev_idx, s_drp, q4_mem::device);
                ops.release(dev_idx, s_ds, q4_mem::device);
                ops.release(dev_idx, s_do, q4_mem::device);
                ops.release(dev_idx, s_ref, q4_mem::device);
            }
            ops.release(dev_idx, dq16, q4_mem::device);
            ops.release(dev_idx, dk16, q4_mem::device);
            ops.release(dev_idx, dv16, q4_mem::device);
            ops.release(dev_idx, dr16, q4_mem::device);
            ops.release(dev_idx, ds16, q4_mem::device);
            ops.release(dev_idx, do16, q4_mem::device);
            ops.release(dev_idx, dr_o, q4_mem::device);
        }
        check(fmt_ok && nonpos_denom_ok && short_aux_ok && bad_kvh_rejected && t16_guards_ok,
              "P1.6 Inkling split, unsplit & T=16 WMMA/PF4 attn: route counters, F32/F16/FP8 unsplit parity, -Inf sink & kv_cap guards");

        ops.release(dev_idx, dq, q4_mem::device);
        ops.release(dev_idx, dk, q4_mem::device);
        ops.release(dev_idx, dv, q4_mem::device);
        ops.release(dev_idx, dr, q4_mem::device);
        ops.release(dev_idx, ds, q4_mem::device);
        ops.release(dev_idx, dg, q4_mem::device);
        ops.release(dev_idx, do1, q4_mem::device);
        ops.release(dev_idx, do2, q4_mem::device);
        ops.release(dev_idx, daux, q4_mem::device);
        ops.release(dev_idx, dpos, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 5f. P1.7 + N1.2 + N1.4: Inkling private HIP opcodes 1001, 1002, 1003.
    //     Never submitted on CUDA; verified for clean refusal on non-RDNA HIP.
    // -------------------------------------------------------------------------
    if (is_hip) {
        // 5f-1: Opcode 1001 (Ik2AttnResDualDesc) with nq_attn=1,3 and up to 16 states vs q4_ik2_attn_res.
        {
            Rng rng(0x1001aabbull + (uint64_t) dev_idx);
            const int E = 256, NS = 16, TMAX = 8;
            std::vector<void *> dbank(NS, nullptr), dblk(NS, nullptr);
            for (int i = 0; i < NS; ++i) {
                std::vector<float> hb((size_t) TMAX * E), hk((size_t) TMAX * E);
                for (auto & v : hb) v = rng.uniform(-0.5f, 0.5f);
                for (auto & v : hk) v = rng.uniform(-0.5f, 0.5f);
                dbank[i] = ops.alloc(dev_idx, hb.size() * sizeof(float), q4_mem::device);
                dblk[i]  = ops.alloc(dev_idx, hk.size() * sizeof(float), q4_mem::device);
                ops.copy(l_fast, dbank[i], hb.data(), hb.size() * sizeof(float));
                ops.copy(l_fast, dblk[i], hk.data(), hk.size() * sizeof(float));
            }
            std::vector<float> hq((size_t) 3 * E), hq1((size_t) 2 * E), hq2((size_t) 2 * E);
            for (auto & v : hq)  v = rng.uniform(-0.5f, 0.5f);
            for (auto & v : hq1) v = rng.uniform(-0.5f, 0.5f);
            for (auto & v : hq2) v = rng.uniform(-0.5f, 0.5f);
            void * dq_a  = ops.alloc(dev_idx, hq.size() * sizeof(float), q4_mem::device);
            void * dq_m1 = ops.alloc(dev_idx, hq1.size() * sizeof(float), q4_mem::device);
            void * dq_m2 = ops.alloc(dev_idx, hq2.size() * sizeof(float), q4_mem::device);
            ops.copy(l_fast, dq_a, hq.data(), hq.size() * sizeof(float));
            ops.copy(l_fast, dq_m1, hq1.data(), hq1.size() * sizeof(float));
            ops.copy(l_fast, dq_m2, hq2.data(), hq2.size() * sizeof(float));

            void * dm_out[4] = {}, * dm_ref[4] = {}, * da_out[3] = {}, * da_ref[3] = {};
            for (int j = 0; j < 4; ++j) {
                dm_out[j] = ops.alloc(dev_idx, (size_t) TMAX * E * sizeof(float), q4_mem::device);
                dm_ref[j] = ops.alloc(dev_idx, (size_t) TMAX * E * sizeof(float), q4_mem::device);
            }
            for (int j = 0; j < 3; ++j) {
                da_out[j] = ops.alloc(dev_idx, (size_t) TMAX * E * sizeof(float), q4_mem::device);
                da_ref[j] = ops.alloc(dev_idx, (size_t) TMAX * E * sizeof(float), q4_mem::device);
            }

            bool op1001_ok = true;
            for (int nq_a : {1, 3}) {
                for (int T_cur : {1, 4, 8}) {
                    Ik2AttnResDualDesc dd{};
                    dd.T = T_cur; dd.E = E; dd.nq_attn = nq_a;
                    dd.n_bank_states = NS; dd.n_blk_states = NS; dd.rms_eps = 1e-6f;
                    for (int i = 0; i < NS; ++i) dd.bank_states[i] = static_cast<const float *>(dbank[i]);
                    for (int i = 0; i < NS - 1; ++i) dd.blk_states[i] = static_cast<const float *>(dblk[i]);
                    dd.d_h    = static_cast<const float *>(dblk[NS - 1]);
                    dd.msg_q  = static_cast<const float *>(dq_m1);
                    dd.msg_q2 = static_cast<const float *>(dq_m2);
                    dd.attn_q = static_cast<const float *>(dq_a);
                    for (int j = 0; j < 4; ++j) dd.msg_outs[j]  = static_cast<float *>(dm_out[j]);
                    for (int j = 0; j < nq_a; ++j) dd.attn_outs[j] = static_cast<float *>(da_out[j]);

                    // Sentinel fill to verify non-RDNA or alias refusals leave outputs untouched.
                    std::vector<float> sent((size_t) T_cur * E, -321.0f);
                    ops.copy(l_fast, dm_out[0], sent.data(), sent.size() * sizeof(float));

                    int32_t ok_flag = 0;
                    q4a_ik2 op{};
                    op.op = 1001; op.fast_moe = 1; op.aux_ptr = &dd; op.aux_out = &ok_flag;
                    ops.ik2_ext(l_fast, op);
                    ops.sync(l_fast);

                    if (!is_rdna32) {
                        std::vector<float> got(sent.size());
                        ops.copy(l_fast, got.data(), dm_out[0], got.size() * sizeof(float));
                        ops.sync(l_fast);
                        if (ok_flag != 0 || got != sent) op1001_ok = false;
                    } else {
                        if (ok_flag != 1) { op1001_ok = false; break; }
                        // Compare against canonical q4_ik2_attn_res for both msg and attn outputs!
                        q4a_ik2 rm{};
                        rm.op = q4_ik2_attn_res; rm.T = T_cur; rm.E = E; rm.nq = 4; rm.n_states = NS; rm.eps = 1e-6f;
                        for (int i = 0; i < NS; ++i) rm.states[i] = static_cast<const float *>(dbank[i]);
                        rm.w = static_cast<const float *>(dq_m1); rm.w2 = static_cast<const float *>(dq_m2);
                        for (int j = 0; j < 4; ++j) rm.outs[j] = static_cast<float *>(dm_ref[j]);
                        ops.ik2_ext(l_rep, rm);

                        q4a_ik2 ra{};
                        ra.op = q4_ik2_attn_res; ra.T = T_cur; ra.E = E; ra.nq = nq_a; ra.n_states = NS; ra.eps = 1e-6f;
                        for (int i = 0; i < NS - 1; ++i) ra.states[i] = static_cast<const float *>(dblk[i]);
                        ra.x = static_cast<const float *>(dblk[NS - 1]);  // last state d_h is un-normed
                        ra.w = static_cast<const float *>(dq_a);
                        for (int j = 0; j < nq_a; ++j) ra.outs[j] = static_cast<float *>(da_ref[j]);
                        ops.ik2_ext(l_rep, ra);
                        ops.sync(l_rep);

                        std::vector<float> g1((size_t) T_cur * E), r1((size_t) T_cur * E);
                        for (int j = 0; j < 4; ++j) {
                            ops.copy(l_fast, g1.data(), dm_out[j], g1.size() * sizeof(float));
                            ops.copy(l_fast, r1.data(), dm_ref[j], r1.size() * sizeof(float));
                            ops.sync(l_fast);
                            const Metrics m = compare(g1, r1, (size_t) T_cur * E);
                            if (m.non_fin || m.max_abs > 1e-4) op1001_ok = false;
                        }
                        for (int j = 0; j < nq_a; ++j) {
                            ops.copy(l_fast, g1.data(), da_out[j], g1.size() * sizeof(float));
                            ops.copy(l_fast, r1.data(), da_ref[j], r1.size() * sizeof(float));
                            ops.sync(l_fast);
                            const Metrics m = compare(g1, r1, (size_t) T_cur * E);
                            if (m.non_fin || m.max_abs > 1e-4) op1001_ok = false;
                        }
                    }
                }
            }
            check(op1001_ok, "P1.7/N1.5 Inkling opcode 1001 dual AttnRes (nq=1,3; 16 states; T=1,4,8) parity & guards");

            for (int i = 0; i < NS; ++i) { ops.release(dev_idx, dbank[i], q4_mem::device); ops.release(dev_idx, dblk[i], q4_mem::device); }
            ops.release(dev_idx, dq_a, q4_mem::device); ops.release(dev_idx, dq_m1, q4_mem::device); ops.release(dev_idx, dq_m2, q4_mem::device);
            for (int j = 0; j < 4; ++j) { ops.release(dev_idx, dm_out[j], q4_mem::device); ops.release(dev_idx, dm_ref[j], q4_mem::device); }
            for (int j = 0; j < 3; ++j) { ops.release(dev_idx, da_out[j], q4_mem::device); ops.release(dev_idx, da_ref[j], q4_mem::device); }
        }

        // 5f-2: Opcode 1002 (Ik2F32RouterDesc): odd NE=127, ties, N1.2 NaN bias/logit, row_bytes=0 & alias refusals.
        {
            Rng rng(0x1002ccddull + (uint64_t) dev_idx);
            const int T = 4, E = 128, NE = 127, K = 8;
            std::vector<float> hfn((size_t) T * E), hwr((size_t) NE * E), hbs(NE);
            for (auto & v : hfn) v = rng.uniform(-0.5f, 0.5f);
            for (auto & v : hwr) v = rng.uniform(-0.3f, 0.3f);
            for (auto & v : hbs) v = rng.uniform(-0.2f, 0.2f);
            // Force exact tie between experts 5 and 17 on token 0.
            for (int c = 0; c < E; ++c) hwr[17 * E + c] = hwr[5 * E + c];
            hbs[17] = hbs[5];

            void * dfn   = ops.alloc(dev_idx, hfn.size() * sizeof(float), q4_mem::device);
            void * dwr   = ops.alloc(dev_idx, hwr.size() * sizeof(float), q4_mem::device);
            void * dbs   = ops.alloc(dev_idx, hbs.size() * sizeof(float), q4_mem::device);
            void * drlog = ops.alloc(dev_idx, (size_t) T * NE * sizeof(float), q4_mem::device);
            void * dsel  = ops.alloc(dev_idx, (size_t) T * K * sizeof(int32_t), q4_mem::device);
            void * dwts  = ops.alloc(dev_idx, (size_t) T * K * sizeof(float), q4_mem::device);
            void * dsr   = ops.alloc(dev_idx, (size_t) T * K * sizeof(int32_t), q4_mem::device);
            void * dwt_r = ops.alloc(dev_idx, (size_t) T * K * sizeof(float), q4_mem::device);
            void * ddon  = ops.alloc(dev_idx, (size_t) T * sizeof(uint32_t), q4_mem::device);
            ops.copy(l_fast, dfn, hfn.data(), hfn.size() * sizeof(float));
            ops.copy(l_fast, dwr, hwr.data(), hwr.size() * sizeof(float));
            ops.copy(l_fast, dbs, hbs.data(), hbs.size() * sizeof(float));
            ops.fill(l_fast, ddon, 0, (size_t) T * sizeof(uint32_t));

            Ik2F32RouterDesc rd{};
            rd.T = T; rd.E = E; rd.n_expert = NE; rd.k_used = K; rd.route_scale = 2.5f;
            rd.w_router_row_bytes = (uint64_t) E * sizeof(float);
            rd.d_fn = static_cast<const float *>(dfn);
            rd.w_router = static_cast<const float *>(dwr);
            rd.router_bias = static_cast<const float *>(dbs);
            rd.d_rlog = static_cast<float *>(drlog);
            rd.d_sel = static_cast<int32_t *>(dsel);
            rd.d_wts = static_cast<float *>(dwts);
            rd.d_done = static_cast<uint32_t *>(ddon);

            // Refusal guards: row_bytes=0 and output/input alias.
            int32_t ok_rb0 = 1, ok_al = 1, ok_main = 0;
            q4a_ik2 op{};
            op.op = 1002; op.fast_moe = 1;
            Ik2F32RouterDesc rd_rb0 = rd; rd_rb0.w_router_row_bytes = 0;
            op.aux_ptr = &rd_rb0; op.aux_out = &ok_rb0;
            ops.ik2_ext(l_fast, op);
            Ik2F32RouterDesc rd_al = rd; rd_al.d_rlog = const_cast<float *>(rd.d_fn);
            op.aux_ptr = &rd_al; op.aux_out = &ok_al;
            ops.ik2_ext(l_fast, op);

            op.aux_ptr = &rd; op.aux_out = &ok_main;
            ops.ik2_ext(l_fast, op);
            ops.sync(l_fast);

            bool op1002_ok = (ok_rb0 == 0 && ok_al == 0);
            if (!is_rdna32) {
                if (ok_main != 0) op1002_ok = false;
            } else {
                if (ok_main != 1) op1002_ok = false;
                // Canonical reference q4_ik2_sigmoid_router on the computed d_rlog.
                q4a_ik2 rr{};
                rr.op = q4_ik2_sigmoid_router; rr.T = T; rr.n_expert = NE; rr.k_used = K; rr.route_scale = 2.5f;
                rr.x = static_cast<const float *>(drlog);
                rr.y_in = static_cast<const float *>(dbs);
                rr.sel_out = static_cast<int32_t *>(dsr);
                rr.wts_out = static_cast<float *>(dwt_r);
                ops.ik2_ext(l_rep, rr);
                ops.sync(l_rep);

                std::vector<int32_t> hsf((size_t) T * K), hsr((size_t) T * K);
                std::vector<float>   hwf((size_t) T * K), hwr_v((size_t) T * K), hrlog((size_t) T * NE);
                ops.copy(l_fast, hsf.data(), dsel, hsf.size() * sizeof(int32_t));
                ops.copy(l_fast, hsr.data(), dsr, hsr.size() * sizeof(int32_t));
                ops.copy(l_fast, hwf.data(), dwts, hwf.size() * sizeof(float));
                ops.copy(l_fast, hwr_v.data(), dwt_r, hwr_v.size() * sizeof(float));
                ops.copy(l_fast, hrlog.data(), drlog, hrlog.size() * sizeof(float));
                ops.sync(l_fast);
                // Independent CPU verification of the router matmul X @ W_router^T!
                for (int t = 0; t < T && op1002_ok; ++t) {
                    for (int e = 0; e < NE; ++e) {
                        double dot = 0.0;
                        for (int c = 0; c < E; ++c) {
                            dot += (double) hfn[(size_t) t * E + c] * (double) hwr[(size_t) e * E + c];
                        }
                        if (!std::isfinite(hrlog[(size_t) t * NE + e]) ||
                            std::fabs((double) hrlog[(size_t) t * NE + e] - dot) > 1e-4) {
                            op1002_ok = false;
                            break;
                        }
                    }
                }
                if (hsf != hsr) op1002_ok = false;
                for (size_t i = 0; i < hwf.size(); ++i) {
                    if (!std::isfinite(hwf[i]) || !std::isfinite(hwr_v[i]) || std::fabs(hwf[i] - hwr_v[i]) > 1e-5f) {
                        op1002_ok = false;
                    }
                }
                for (int t = 0; t < T && op1002_ok; ++t) {
                    double wsum = 0.0;
                    for (int k = 0; k < K; ++k) wsum += (double) hwf[(size_t) t * K + k];
                    if (!std::isfinite(wsum) || std::fabs(wsum - (double) rd.route_scale) > 1e-4) {
                        op1002_ok = false;
                    }
                }

                // N1.2 exact NaN-bias & NaN-logit test:
                // Token 0: NE=2, k=2, logits=[0, 0], bias=[0, NaN] -> MUST pick [0, -1] (NEVER duplicate [0, 0]!).
                // Token 1: logits=[NaN, 0.5], bias=[10.0, 0.0] -> MUST pick [1, -1].
                // Token 2: logits=[NaN, NaN], bias=[0.0, 0.0] -> MUST pick [-1, -1], wts=[0, 0].
                std::vector<float> hfn3(3 * E, 0.0f);
                std::vector<float> hwr2(2 * E, 0.0f);
                std::vector<float> hbs2(2, 0.0f);
                hwr2[0 * E + 0] = 1.0f; hwr2[1 * E + 1] = 1.0f;
                // Token 0: x=[0,0] -> logits=[0,0]; bias=[0, NaN]
                hbs2[0] = 0.0f; hbs2[1] = std::numeric_limits<float>::quiet_NaN();
                ops.copy(l_fast, dfn, hfn3.data(), hfn3.size() * sizeof(float));
                ops.copy(l_fast, dwr, hwr2.data(), hwr2.size() * sizeof(float));
                ops.copy(l_fast, dbs, hbs2.data(), hbs2.size() * sizeof(float));
                ops.fill(l_fast, ddon, 0, 3u * sizeof(uint32_t));
                Ik2F32RouterDesc rn = rd;
                rn.T = 1; rn.n_expert = 2; rn.k_used = 2;
                int32_t ok_n = 0;
                op.aux_ptr = &rn; op.aux_out = &ok_n;
                ops.ik2_ext(l_fast, op);
                ops.sync(l_fast);
                int32_t sel_n[2] = {99, 99};
                float   wt_n[2]  = {-1.0f, -1.0f};
                ops.copy(l_fast, sel_n, dsel, 2 * sizeof(int32_t));
                ops.copy(l_fast, wt_n, dwts, 2 * sizeof(float));
                ops.sync(l_fast);
                if (ok_n != 1 || sel_n[0] != 0 || sel_n[1] != -1 || !std::isfinite(wt_n[0]) || wt_n[1] != 0.0f) {
                    op1002_ok = false;
                }
                // Now finite bias [10, 0] with NaN weight on expert 0 (so only logit[0]=NaN while logit[1]=0.5)
                // and all-NaN input on token 1 (so both logits are NaN -> [-1, -1]).
                hbs2[0] = 10.0f; hbs2[1] = 0.0f;
                hwr2[0 * E + 0] = std::numeric_limits<float>::quiet_NaN();
                hwr2[1 * E + 1] = 1.0f;
                hfn3[0 * E + 0] = 1.0f;
                hfn3[0 * E + 1] = 0.5f;
                hfn3[1 * E + 0] = std::numeric_limits<float>::quiet_NaN();
                hfn3[1 * E + 1] = std::numeric_limits<float>::quiet_NaN();
                ops.copy(l_fast, dwr, hwr2.data(), hwr2.size() * sizeof(float));
                ops.copy(l_fast, dfn, hfn3.data(), 2 * E * sizeof(float));
                ops.copy(l_fast, dbs, hbs2.data(), hbs2.size() * sizeof(float));
                ops.fill(l_fast, ddon, 0, 2u * sizeof(uint32_t));
                rn.T = 2;
                ok_n = 0;
                ops.ik2_ext(l_fast, op);
                ops.sync(l_fast);
                int32_t sel_n2[4] = {};
                float   wt_n2[4]  = {};
                ops.copy(l_fast, sel_n2, dsel, 4 * sizeof(int32_t));
                ops.copy(l_fast, wt_n2, dwts, 4 * sizeof(float));
                ops.sync(l_fast);
                if (ok_n != 1 || sel_n2[0] != 1 || sel_n2[1] != -1 || wt_n2[1] != 0.0f ||
                    sel_n2[2] != -1 || sel_n2[3] != -1 || wt_n2[2] != 0.0f || wt_n2[3] != 0.0f) {
                    op1002_ok = false;
                }
            }
            check(op1002_ok, "P1.7/N1.2 Inkling opcode 1002: odd NE=127, ties, NaN bias/logit (no [0,0] dup), row_bytes=0/alias");

            ops.release(dev_idx, dfn, q4_mem::device);
            ops.release(dev_idx, dwr, q4_mem::device);
            ops.release(dev_idx, dbs, q4_mem::device);
            ops.release(dev_idx, drlog, q4_mem::device);
            ops.release(dev_idx, dsel, q4_mem::device);
            ops.release(dev_idx, dwts, q4_mem::device);
            ops.release(dev_idx, dsr, q4_mem::device);
            ops.release(dev_idx, dwt_r, q4_mem::device);
            ops.release(dev_idx, ddon, q4_mem::device);
        }

        // 5f-3: Opcode 1003 (Ik2LoopBlendNormDesc): exact reduction order checks
        // (E=1024 y[0]=4096 y[2,4,6,8,10,12,14]=1 -> 2^24+6; E=4096 y[0]=4096 y[1024..1027]=1 -> mean_sq=4096;
        //  plus E=1028 nq=3 T=2 parity vs canonical loop_blend + multi_norm, and overlap/T=9 guards).
        {
            const int E = 1024, R = 16;
            std::vector<float> hg(R, 0.0f), hwf((size_t) E * R, 0.0f), hwg((size_t) E * R, 0.0f);
            std::vector<float> hx(E, 0.0f), hm(E, 0.0f), hnw(E, 1.0f);
            // Analytical reduction-order check for E=1024: exact quad + 16-lane butterfly gives 2^24 + 6.
            hx[0] = 4096.0f;
            for (int idx : {2, 4, 6, 8, 10, 12, 14}) hx[idx] = 1.0f;

            void * dg   = ops.alloc(dev_idx, hg.size() * sizeof(float), q4_mem::device);
            void * dwf  = ops.alloc(dev_idx, hwf.size() * sizeof(float), q4_mem::device);
            void * dwg  = ops.alloc(dev_idx, hwg.size() * sizeof(float), q4_mem::device);
            void * dx   = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
            void * dm   = ops.alloc(dev_idx, hm.size() * sizeof(float), q4_mem::device);
            void * dnw  = ops.alloc(dev_idx, hnw.size() * sizeof(float), q4_mem::device);
            void * do1  = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
            void * dsq  = ops.alloc(dev_idx, 64u * sizeof(float), q4_mem::device);
            void * ddon = ops.alloc(dev_idx, sizeof(uint32_t), q4_mem::device);
            ops.copy(l_fast, dg, hg.data(), hg.size() * sizeof(float));
            ops.copy(l_fast, dwf, hwf.data(), hwf.size() * sizeof(float));
            ops.copy(l_fast, dwg, hwg.data(), hwg.size() * sizeof(float));
            ops.copy(l_fast, dx, hx.data(), hx.size() * sizeof(float));
            ops.copy(l_fast, dm, hm.data(), hm.size() * sizeof(float));
            ops.copy(l_fast, dnw, hnw.data(), hnw.size() * sizeof(float));
            ops.fill(l_fast, ddon, 0, sizeof(uint32_t));

            Ik2LoopBlendNormDesc bd{};
            bd.T = 1; bd.E = E; bd.R = R; bd.nq = 1; bd.rms_eps = 0.0f;
            bd.g_all[0]  = static_cast<const float *>(dg);
            bd.w_f[0]    = static_cast<const float *>(dwf);
            bd.w_g[0]    = static_cast<const float *>(dwg);
            bd.x_src[0]  = static_cast<const float *>(dx);
            bd.m_src[0]  = static_cast<const float *>(dm);
            bd.norm_w[0] = static_cast<const float *>(dnw);
            bd.out[0]    = static_cast<float *>(do1);
            bd.d_sq_buf  = static_cast<float *>(dsq);
            bd.d_done    = static_cast<uint32_t *>(ddon);

            int32_t ok_rep = 1, ok_t9 = 1, ok_ov = 1, ok_sq_ov = 1, ok_fast = 0;
            q4a_ik2 op{};
            op.op = 1003; op.fast_moe = 1;
            op.aux_ptr = &bd; op.aux_out = &ok_rep;
            ops.ik2_ext(l_rep, op);
            Ik2LoopBlendNormDesc bd_t9 = bd; bd_t9.T = 9;
            op.aux_ptr = &bd_t9; op.aux_out = &ok_t9;
            ops.ik2_ext(l_fast, op);
            Ik2LoopBlendNormDesc bd_ov = bd; bd_ov.out[0] = static_cast<float *>(dx);
            op.aux_ptr = &bd_ov; op.aux_out = &ok_ov;
            ops.ik2_ext(l_fast, op);
            Ik2LoopBlendNormDesc bd_sq = bd; bd_sq.d_sq_buf = static_cast<float *>(do1);
            op.aux_ptr = &bd_sq; op.aux_out = &ok_sq_ov;
            ops.ik2_ext(l_fast, op);

            std::vector<float> sent(E, -123.0f);
            ops.copy(l_fast, do1, sent.data(), sent.size() * sizeof(float));
            op.aux_ptr = &bd; op.aux_out = &ok_fast;
            ops.ik2_ext(l_fast, op);
            ops.sync(l_fast);
            std::vector<float> hout(E);
            ops.copy(l_fast, hout.data(), do1, hout.size() * sizeof(float));
            ops.sync(l_fast);

            bool op1003_ok = (ok_rep == 0 && ok_t9 == 0 && ok_ov == 0 && ok_sq_ov == 0);
            if (!is_rdna32) {
                if (ok_fast != 0 || hout != sent) op1003_ok = false;
            } else {
                const float expected_quad = 4096.0f * (1.0f / std::sqrt((16777216.0f + 6.0f) / 1024.0f));
                if (ok_fast != 1 || hout[0] != expected_quad) op1003_ok = false;
                // Check ALL E elements of E=1024 output for finiteness & exact values, plus d_done reset == 0u!
                for (int i = 0; i < E && op1003_ok; ++i) {
                    const float exp_i = hx[i] * (1.0f / std::sqrt((16777216.0f + 6.0f) / 1024.0f));
                    if (!std::isfinite(hout[i]) || std::fabs(hout[i] - exp_i) > 1e-5f) op1003_ok = false;
                }
                uint32_t done_after = 99u;
                ops.copy(l_fast, &done_after, ddon, sizeof(uint32_t));
                ops.sync(l_fast);
                if (done_after != 0u) op1003_ok = false;
                // Repeated back-to-back call WITHOUT host refill of d_done must produce bit-identical output & reset d_done!
                ops.copy(l_fast, do1, sent.data(), sent.size() * sizeof(float));
                int32_t ok_fast2 = 0;
                op.aux_ptr = &bd; op.aux_out = &ok_fast2;
                ops.ik2_ext(l_fast, op);
                ops.sync(l_fast);
                std::vector<float> hout2(E);
                ops.copy(l_fast, hout2.data(), do1, hout2.size() * sizeof(float));
                ops.copy(l_fast, &done_after, ddon, sizeof(uint32_t));
                ops.sync(l_fast);
                if (ok_fast2 != 1 || done_after != 0u || hout2 != hout) op1003_ok = false;

                // P1.7 E=4096: y[0]=4096, y[1024..1027]=1 -> per-thread stride-1024 sum keeps sq_all == 2^24
                // so mean_sq == 4096.0f and out[0] == 64.0f bit-exact to canonical q4k_ik2_multi_norm!
                const int E4 = 4096;
                std::vector<float> hx4(E4, 0.0f), hm4(E4, 0.0f), hnw4(E4, 1.0f), hwf4((size_t) E4 * R, 0.0f);
                hx4[0] = 4096.0f;
                for (int idx = 1024; idx <= 1027; ++idx) hx4[idx] = 1.0f;
                void * dwf4 = ops.alloc(dev_idx, hwf4.size() * sizeof(float), q4_mem::device);
                void * dwg4 = ops.alloc(dev_idx, hwf4.size() * sizeof(float), q4_mem::device);
                void * dx4  = ops.alloc(dev_idx, hx4.size() * sizeof(float), q4_mem::device);
                void * dm4  = ops.alloc(dev_idx, hm4.size() * sizeof(float), q4_mem::device);
                void * dnw4 = ops.alloc(dev_idx, hnw4.size() * sizeof(float), q4_mem::device);
                void * do4  = ops.alloc(dev_idx, hx4.size() * sizeof(float), q4_mem::device);
                void * dr4  = ops.alloc(dev_idx, hx4.size() * sizeof(float), q4_mem::device);
                ops.copy(l_fast, dwf4, hwf4.data(), hwf4.size() * sizeof(float));
                ops.copy(l_fast, dwg4, hwf4.data(), hwf4.size() * sizeof(float));
                ops.copy(l_fast, dx4, hx4.data(), hx4.size() * sizeof(float));
                ops.copy(l_fast, dm4, hm4.data(), hm4.size() * sizeof(float));
                ops.copy(l_fast, dnw4, hnw4.data(), hnw4.size() * sizeof(float));
                ops.fill(l_fast, ddon, 0, sizeof(uint32_t));

                Ik2LoopBlendNormDesc bd4 = bd;
                bd4.E = E4;
                bd4.w_f[0] = static_cast<const float *>(dwf4);
                bd4.w_g[0] = static_cast<const float *>(dwg4);
                bd4.x_src[0] = static_cast<const float *>(dx4);
                bd4.m_src[0] = static_cast<const float *>(dm4);
                bd4.norm_w[0] = static_cast<const float *>(dnw4);
                bd4.out[0] = static_cast<float *>(do4);
                int32_t ok_4096 = 0;
                op.aux_ptr = &bd4; op.aux_out = &ok_4096;
                ops.ik2_ext(l_fast, op);
                // Canonical q4_ik2_multi_norm reference on the same vector!
                q4a_ik2 mn{};
                mn.op = q4_ik2_multi_norm; mn.T = 1; mn.E = E4; mn.nq = 1; mn.eps = 0.0f;
                mn.norm_xs[0]   = static_cast<const float *>(dx4);
                mn.norm_ws[0]   = static_cast<const float *>(dnw4);
                mn.norm_outs[0] = static_cast<float *>(dr4);
                ops.ik2_ext(l_rep, mn);
                ops.sync(l_fast);
                std::vector<float> ho4(E4), hr4(E4);
                ops.copy(l_fast, ho4.data(), do4, ho4.size() * sizeof(float));
                ops.copy(l_fast, hr4.data(), dr4, hr4.size() * sizeof(float));
                ops.sync(l_fast);
                if (ok_4096 != 1 || std::memcmp(&ho4[0], &hr4[0], sizeof(float)) != 0 || ho4[0] != 64.0f) {
                    op1003_ok = false;
                }
                for (int i = 0; i < E4 && op1003_ok; ++i) {
                    if (!std::isfinite(ho4[i]) || !std::isfinite(hr4[i]) || std::fabs(ho4[i] - hr4[i]) > 1e-5f) {
                        op1003_ok = false;
                    }
                }
                ops.release(dev_idx, dwf4, q4_mem::device);
                ops.release(dev_idx, dwg4, q4_mem::device);
                ops.release(dev_idx, dx4, q4_mem::device);
                ops.release(dev_idx, dm4, q4_mem::device);
                ops.release(dev_idx, dnw4, q4_mem::device);
                ops.release(dev_idx, do4, q4_mem::device);
                ops.release(dev_idx, dr4, q4_mem::device);

                // Also test E=1028, nq=3, T=2 random values against canonical loop_blend + multi_norm!
                const int E1028 = 1028, T2 = 2, NQ3 = 3;
                Rng r1003(0x10031028ull + (uint64_t) dev_idx);
                void * dsq3  = ops.alloc(dev_idx, (size_t) T2 * NQ3 * 64u * sizeof(float), q4_mem::device);
                void * ddon3 = ops.alloc(dev_idx, (size_t) T2 * NQ3 * sizeof(uint32_t), q4_mem::device);
                ops.fill(l_fast, ddon3, 0, (size_t) T2 * NQ3 * sizeof(uint32_t));
                void * dg3[3] = {}, * dwf3[3] = {}, * dwg3[3] = {}, * dx3[3] = {}, * dm3[3] = {}, * dnw3[3] = {};
                void * do3[3] = {}, * dr3[3] = {}, * dt3[3] = {};
                Ik2LoopBlendNormDesc bd3{};
                bd3.T = T2; bd3.E = E1028; bd3.R = R; bd3.nq = NQ3; bd3.rms_eps = 1e-6f;
                bd3.d_sq_buf = static_cast<float *>(dsq3);
                bd3.d_done   = static_cast<uint32_t *>(ddon3);
                for (int q = 0; q < NQ3; ++q) {
                    std::vector<float> vg((size_t) T2 * R), vwf((size_t) E1028 * R), vwg((size_t) E1028 * R);
                    std::vector<float> vx((size_t) T2 * E1028), vm((size_t) T2 * E1028), vnw(E1028);
                    for (auto & v : vg)  v = r1003.uniform(-0.4f, 0.4f);
                    for (auto & v : vwf) v = r1003.uniform(-0.2f, 0.2f);
                    for (auto & v : vwg) v = r1003.uniform(-0.2f, 0.2f);
                    for (auto & v : vx)  v = r1003.uniform(-1.0f, 1.0f);
                    for (auto & v : vm)  v = r1003.uniform(-1.0f, 1.0f);
                    for (auto & v : vnw) v = r1003.uniform(0.5f, 1.5f);
                    dg3[q]  = ops.alloc(dev_idx, vg.size() * sizeof(float), q4_mem::device);
                    dwf3[q] = ops.alloc(dev_idx, vwf.size() * sizeof(float), q4_mem::device);
                    dwg3[q] = ops.alloc(dev_idx, vwg.size() * sizeof(float), q4_mem::device);
                    dx3[q]  = ops.alloc(dev_idx, vx.size() * sizeof(float), q4_mem::device);
                    dm3[q]  = ops.alloc(dev_idx, vm.size() * sizeof(float), q4_mem::device);
                    dnw3[q] = ops.alloc(dev_idx, vnw.size() * sizeof(float), q4_mem::device);
                    do3[q]  = ops.alloc(dev_idx, vx.size() * sizeof(float), q4_mem::device);
                    dr3[q]  = ops.alloc(dev_idx, vx.size() * sizeof(float), q4_mem::device);
                    dt3[q]  = ops.alloc(dev_idx, vx.size() * sizeof(float), q4_mem::device);
                    ops.copy(l_fast, dg3[q], vg.data(), vg.size() * sizeof(float));
                    ops.copy(l_fast, dwf3[q], vwf.data(), vwf.size() * sizeof(float));
                    ops.copy(l_fast, dwg3[q], vwg.data(), vwg.size() * sizeof(float));
                    ops.copy(l_fast, dx3[q], vx.data(), vx.size() * sizeof(float));
                    ops.copy(l_fast, dm3[q], vm.data(), vm.size() * sizeof(float));
                    ops.copy(l_fast, dnw3[q], vnw.data(), vnw.size() * sizeof(float));
                    bd3.g_all[q]  = static_cast<const float *>(dg3[q]);
                    bd3.w_f[q]    = static_cast<const float *>(dwf3[q]);
                    bd3.w_g[q]    = static_cast<const float *>(dwg3[q]);
                    bd3.x_src[q]  = static_cast<const float *>(dx3[q]);
                    bd3.m_src[q]  = static_cast<const float *>(dm3[q]);
                    bd3.norm_w[q] = static_cast<const float *>(dnw3[q]);
                    bd3.out[q]    = static_cast<float *>(do3[q]);
                }
                int32_t ok_1028 = 0;
                op.aux_ptr = &bd3; op.aux_out = &ok_1028;
                ops.ik2_ext(l_fast, op);
                // Canonical loop_blend + multi_norm reference
                q4a_ik2 mn3{};
                mn3.op = q4_ik2_multi_norm; mn3.T = T2; mn3.E = E1028; mn3.nq = NQ3; mn3.eps = 1e-6f;
                for (int q = 0; q < NQ3; ++q) {
                    q4a_ik2 lb{};
                    lb.op = q4_ik2_loop_up_blend; lb.T = T2; lb.E = E1028; lb.n_ff = R; lb.nq = 1;
                    lb.x = static_cast<const float *>(dx3[q]);
                    lb.y_in = static_cast<const float *>(dm3[q]);
                    lb.f_pre = static_cast<const float *>(dg3[q]);
                    lb.w = static_cast<const float *>(dwf3[q]);
                    lb.w2 = static_cast<const float *>(dwg3[q]);
                    lb.out = static_cast<float *>(dt3[q]);
                    ops.ik2_ext(l_rep, lb);
                    mn3.norm_xs[q]   = static_cast<const float *>(dt3[q]);
                    mn3.norm_ws[q]   = static_cast<const float *>(dnw3[q]);
                    mn3.norm_outs[q] = static_cast<float *>(dr3[q]);
                }
                ops.ik2_ext(l_rep, mn3);
                ops.sync(l_fast);
                if (ok_1028 != 1) op1003_ok = false;
                for (int q = 0; q < NQ3; ++q) {
                    std::vector<float> hoq((size_t) T2 * E1028), hrq((size_t) T2 * E1028);
                    ops.copy(l_fast, hoq.data(), do3[q], hoq.size() * sizeof(float));
                    ops.copy(l_fast, hrq.data(), dr3[q], hrq.size() * sizeof(float));
                    ops.sync(l_fast);
                    const Metrics m3 = compare(hoq, hrq, (size_t) T2 * E1028);
                    if (m3.non_fin != 0 || m3.max_abs > 1e-4) op1003_ok = false;
                    ops.release(dev_idx, dg3[q], q4_mem::device); ops.release(dev_idx, dwf3[q], q4_mem::device);
                    ops.release(dev_idx, dwg3[q], q4_mem::device); ops.release(dev_idx, dx3[q], q4_mem::device);
                    ops.release(dev_idx, dm3[q], q4_mem::device); ops.release(dev_idx, dnw3[q], q4_mem::device);
                    ops.release(dev_idx, do3[q], q4_mem::device); ops.release(dev_idx, dr3[q], q4_mem::device);
                    ops.release(dev_idx, dt3[q], q4_mem::device);
                }
                ops.release(dev_idx, dsq3, q4_mem::device);
                ops.release(dev_idx, ddon3, q4_mem::device);
            }
            check(op1003_ok, "P1.7 Inkling opcode 1003: E=1024 exact 2^24+6, E=4096 exact mean_sq=4096, E=1028 nq=3 parity & guards");

            ops.release(dev_idx, dg, q4_mem::device);
            ops.release(dev_idx, dwf, q4_mem::device);
            ops.release(dev_idx, dwg, q4_mem::device);
            ops.release(dev_idx, dx, q4_mem::device);
            ops.release(dev_idx, dm, q4_mem::device);
            ops.release(dev_idx, dnw, q4_mem::device);
            ops.release(dev_idx, do1, q4_mem::device);
            ops.release(dev_idx, dsq, q4_mem::device);
            ops.release(dev_idx, ddon, q4_mem::device);
        }
    } else {
        skip_check("N1.4 Private HIP opcodes 1001/1002/1003 skipped cleanly on non-HIP backend");
    }

    // -------------------------------------------------------------------------
    // 5g. N0.1 + F1.1 + F1.2 + G1.1 + G1.2 + P1.5 + P1.11: Non-uniform FITQ repacked experts,
    //     guarded single-field split y2 & V100 scratch, 4-stream HC combine epilogue (G1.1),
    //     negative-dev & overflow reserve_fast/reserve_fitq (G1.2), generation increment &
    //     failed first-sync quarantine (P1.5), and grouped FITQ max_experts bounds (P1.11).
    // -------------------------------------------------------------------------
    {
        // F1.2 + G1.2: reserve_fast & reserve_fitq negative/OOB dev and overflow MUST throw while preserving prior gen!
        ops.reserve_fitq(dev_idx, 1u << 19);
        const uint64_t gen_before_bad = ops.fitq_scratch_generation(dev_idx);
        bool g12_ok = (gen_before_bad > 0u);
        auto must_throw_fn = [&](const auto & fn) {
            bool threw = false;
            try { fn(); } catch (...) { threw = true; }
            if (!threw) g12_ok = false;
        };
        must_throw_fn([&]() { ops.reserve_fitq(dev_idx, (1ull << 62) + 1ull); });
        must_throw_fn([&]() { ops.reserve_fitq(-1, 1024u); });
        must_throw_fn([&]() { ops.reserve_fitq(ops.n_devices(), 1024u); });
        must_throw_fn([&]() { ops.reserve_fast(dev_idx, (1ull << 62) + 1ull); });
        must_throw_fn([&]() { ops.reserve_fast(-1, 1024u); });
        must_throw_fn([&]() { ops.reserve_fast(ops.n_devices(), 1024u); });
        if (ops.fitq_scratch_generation(dev_idx) != gen_before_bad) g12_ok = false;

        // F5.0.1 + P1.5: reserve_fast first reserve, equal reserve, successful growth, and
        // graph_scratch_generation() tracking on BOTH device indices (0 and 1)!
        const uint64_t gsg_0 = ops.graph_scratch_generation(dev_idx);
        ops.reserve_fast(dev_idx, 1024u);
        const uint64_t gsg_1 = ops.graph_scratch_generation(dev_idx);
        ops.reserve_fast(dev_idx, 1024u);  // equal reserve: generation MUST stay unchanged
        const uint64_t gsg_2 = ops.graph_scratch_generation(dev_idx);
        ops.reserve_fast(dev_idx, 4096u);  // growth: generation MUST bump
        const uint64_t gsg_3 = ops.graph_scratch_generation(dev_idx);
        if (!(gsg_1 >= gsg_0 && gsg_2 == gsg_1 && gsg_3 > gsg_2)) g12_ok = false;

        // P1.5: growing reserve_fitq MUST increment fitq_scratch_generation and graph_scratch_generation!
        ops.reserve_fitq(dev_idx, 1u << 20);
        const uint64_t fitq_gen = ops.fitq_scratch_generation(dev_idx);
        const bool gen_grew = (fitq_gen > gen_before_bad) && (ops.graph_scratch_generation(dev_idx) > gsg_3);

        // F5.0.1 + P1.5 + N1.5: Capture REAL FITQ mm, Q8/fast-scratch op, and TC-scratch op across
        // reserve_fitq growth, reserve_fast growth, reserve_tc(0) release, sync-fail quarantine (with
        // identical passing pre-fault mm control and ScopedEnvVar), Client unbound handle / null callback
        // checks, and per-device open_mixed isolation!
        bool sync_fail_quarantine_ok = true;
        if (const maya_backend_ops_v1 * tbl_iso = maya_gpu_ops_v1()) {
            try {
                q4::gpu_backend_options iso_opts{};
                iso_opts.devices = {di.index};
                std::unique_ptr<q4_dev_ops> iso = q4::open_backend(tbl_iso, iso_opts);
                q4_launch il{0, q4_queue_compute, {}};
                il.mode.fast        = true;
                il.mode.prompt_fast = true;
                il.mode.any_fast    = true;

                // Fresh-backend F5.0.1 check on device 0 of iso (first reserve, equal reserve, growth):
                const uint64_t fg_s0 = iso->graph_scratch_generation(0);
                iso->reserve_fast(0, 1024u);
                const uint64_t fg_s1 = iso->graph_scratch_generation(0);
                iso->reserve_fast(0, 1024u);
                const uint64_t fg_s2 = iso->graph_scratch_generation(0);
                iso->reserve_fast(0, 2048u);
                const uint64_t fg_s3 = iso->graph_scratch_generation(0);
                if (!(fg_s1 > fg_s0 && fg_s2 == fg_s1 && fg_s3 > fg_s2)) {
                    std::printf("    [5g syncQ] f501_iso s0=%" PRIu64 " s1=%" PRIu64 " s2=%" PRIu64 " s3=%" PRIu64 "\n", fg_s0, fg_s1, fg_s2, fg_s3);
                    sync_fail_quarantine_ok = false;
                }

                iso->reserve_fitq(0, 1u << 20);
                const int MN = 16, MK = 64;
                const size_t ms_b = ((size_t) MN * MK + (size_t) MN * 2u + 63u) & ~63u;
                std::vector<uint8_t> h_mw(ms_b, 128u);
                const uint16_t one_f16 = f32_to_f16(0.25f);
                for (int r = 0; r < MN; ++r) {
                    std::memcpy(h_mw.data() + (size_t) MN * MK + (size_t) r * 2u, &one_f16, 2u);
                    for (int c = 0; c < MK; ++c) h_mw[(size_t) r * MK + c] = (uint8_t) (128 + ((r + c) % 5) - 2);
                }
                q4_fitq_slice_desc msd{};
                msd.off_streams = 0; msd.off_s_row = (size_t) MN * MK; msd.off_out_signs = UINT64_MAX;
                msd.unit = 1.0f; msd.centre256 = 32768; msd.rot_in = 1; msd.rot_out = 1;
                msd.raw_n_out = MN; msd.code = -1; msd.repacked = 0;
                std::vector<float> h_mx(MK, 0.5f);
                void * mw = iso->alloc(0, ms_b, q4_mem::device);
                void * md = iso->alloc(0, sizeof(msd), q4_mem::device);
                void * mx = iso->alloc(0, (size_t) MK * sizeof(float), q4_mem::device);
                void * my = iso->alloc(0, (size_t) MN * sizeof(float), q4_mem::device);
                iso->copy(il, mw, h_mw.data(), ms_b);
                iso->copy(il, md, &msd, sizeof(msd));
                iso->copy(il, mx, h_mx.data(), (size_t) MK * sizeof(float));

                q4a_mm qmm{};
                qmm.w.data = static_cast<const uint8_t *>(mw); qmm.w.type = q4::T_FITQ;
                qmm.w.n_in = MK; qmm.w.n_out = MN;
                qmm.w.fitq = static_cast<const q4_fitq_slice_desc *>(md);
                qmm.w.fitq_rot_in = 1; qmm.w.fitq_rot_out = 1; qmm.w.fitq_code_mask = 1; qmm.w.fitq_dom_code = -1;
                qmm.x = static_cast<const float *>(mx); qmm.ldx = MK;
                qmm.y = static_cast<float *>(my); qmm.ldy = MN; qmm.T = 1; qmm.epi = q4_epi_none;

                // Identical pre-fault passing FITQ mm control!
                iso->mm(il, qmm);
                iso->sync(il);

                // Prepare Q8_0 weight for real Q8/fast-scratch and TC-scratch graph captures:
                const size_t q8_rb = q4::row_bytes(q4::T_Q8_0, MK);
                std::vector<uint8_t> h_q8w((size_t) MN * q8_rb, 0u);
                for (int r = 0; r < MN; ++r) {
                    std::vector<float> rw(MK, 0.25f);
                    quantize_q8_0_row(rw.data(), MK, h_q8w.data() + (size_t) r * q8_rb);
                }
                void * d_q8w = iso->alloc(0, h_q8w.size(), q4_mem::device);
                iso->copy(il, d_q8w, h_q8w.data(), h_q8w.size());
                q4a_mm q8mm{};
                q8mm.w.data = static_cast<const uint8_t *>(d_q8w); q8mm.w.type = q4::T_Q8_0;
                q8mm.w.n_in = MK; q8mm.w.n_out = MN; q8mm.w.row_bytes = q8_rb;
                q8mm.x = static_cast<const float *>(mx); q8mm.ldx = MK;
                q8mm.y = static_cast<float *>(my); q8mm.ldy = MN; q8mm.T = 1; q8mm.epi = q4_epi_none;

                if (iso->info(0).graphs) {
                    // (a1) Client MUST decline unknown / unbound graph handles!
                    bool unbound_threw = false;
                    try { iso->graph_launch(il, 99999); } catch (...) { unbound_threw = true; }
                    if (!unbound_threw) { std::printf("    [5g syncQ] a1 unbound\n"); sync_fail_quarantine_ok = false; }

                    // (a2) Capture REAL FITQ mm, verify replay works, then grow reserve_fitq -> MUST throw!
                    iso->graph_begin(il);
                    iso->mm(il, qmm);
                    const int g_fitq = iso->graph_end(il);
                    iso->graph_launch(il, g_fitq);
                    iso->sync(il);
                    iso->reserve_fitq(0, 1u << 21);
                    bool stale_fitq_threw = false;
                    try { iso->graph_launch(il, g_fitq); } catch (...) { stale_fitq_threw = true; }
                    iso->graph_free(g_fitq);
                    if (!stale_fitq_threw) { std::printf("    [5g syncQ] a2 fitq\n"); sync_fail_quarantine_ok = false; }

                    // (a3) Capture REAL Q8/fast-scratch op, replay works, then grow reserve_fast -> MUST throw!
                    iso->graph_begin(il);
                    iso->mm(il, q8mm);
                    const int g_fast = iso->graph_end(il);
                    iso->graph_launch(il, g_fast);
                    iso->sync(il);
                    iso->reserve_fast(0, 8192u);
                    bool stale_fast_threw = false;
                    try { iso->graph_launch(il, g_fast); } catch (...) { stale_fast_threw = true; }
                    iso->graph_free(g_fast);
                    if (!stale_fast_threw) { std::printf("    [5g syncQ] a3 fast\n"); sync_fail_quarantine_ok = false; }

                    // (a4) P1.5 / N1.5: Reserve TC scratch (mandatory generation advancement), capture a REAL
                    //      TC consumer (HIP non-merged moe_pf_up -> tc_buf + q4g_pf_tc returning true, or grouped
                    //      q4g_pf_tc), replay cleanly, release TC scratch (reserve_tc(0)), and assert BOTH
                    //      generation bump AND stale replay rejection!
                    {
                        const int TC_T = 16, TC_K = 64, TC_N = 64;
                        const size_t tc_rb = q4::row_bytes(q4::T_Q8_0, TC_K);
                        std::vector<uint8_t> h_tcw((size_t) TC_N * tc_rb, 0u);
                        for (int r = 0; r < TC_N; ++r) {
                            std::vector<float> rw(TC_K, 0.125f);
                            quantize_q8_0_row(rw.data(), TC_K, h_tcw.data() + (size_t) r * tc_rb);
                        }
                        std::vector<float> h_tcx((size_t) TC_T * TC_K, 0.5f);
                        std::vector<int32_t> h_tcb(TC_T);
                        for (int i = 0; i < TC_T; ++i) h_tcb[i] = i;
                        const int32_t h_tct[3] = {0, 0, TC_T};
                        void * d_tcw  = iso->alloc(0, h_tcw.size(), q4_mem::device);
                        void * d_tcx  = iso->alloc(0, h_tcx.size() * sizeof(float), q4_mem::device);
                        void * d_tcy  = iso->alloc(0, (size_t) TC_T * TC_N * sizeof(float), q4_mem::device);
                        void * d_tcb  = iso->alloc(0, h_tcb.size() * sizeof(int32_t), q4_mem::device);
                        void * d_tct  = iso->alloc(0, sizeof(h_tct), q4_mem::device);
                        const uint8_t * h_tcptrs[1] = {static_cast<const uint8_t *>(d_tcw)};
                        void * d_tcptrs = iso->alloc(0, sizeof(h_tcptrs), q4_mem::device);
                        iso->copy(il, d_tcw, h_tcw.data(), h_tcw.size());
                        iso->copy(il, d_tcx, h_tcx.data(), h_tcx.size() * sizeof(float));
                        iso->copy(il, d_tcb, h_tcb.data(), h_tcb.size() * sizeof(int32_t));
                        iso->copy(il, d_tct, h_tct, sizeof(h_tct));
                        iso->copy(il, d_tcptrs, h_tcptrs, sizeof(h_tcptrs));

                        q4a_moe tc_moe{};
                        tc_moe.gate.experts = static_cast<const uint8_t * const *>(d_tcptrs);
                        tc_moe.gate.type = q4::T_Q8_0; tc_moe.gate.n_in = TC_K; tc_moe.gate.n_out = TC_N;
                        tc_moe.gate.row_bytes = tc_rb;
                        tc_moe.up = tc_moe.gate;
                        tc_moe.cur = static_cast<const float *>(d_tcx); tc_moe.ldx = TC_K;
                        tc_moe.act = static_cast<float *>(d_tcy); tc_moe.lda = TC_N;
                        tc_moe.T = TC_T; tc_moe.k0 = 1; tc_moe.k_il = 1;
                        tc_moe.n_ff = TC_N; tc_moe.n_embd = TC_K; tc_moe.n_expert = 1;
                        tc_moe.bucket = static_cast<int32_t *>(d_tcb);
                        tc_moe.tiles  = static_cast<int32_t *>(d_tct);
                        tc_moe.n_tiles = 1;

                        q4_tc_budget tcb{};
                        tcb.x16 = (uint64_t) TC_T * (uint64_t) (TC_K + 16) + 4096u;
                        tcb.cs  = 64u;
                        const uint64_t tc_g0 = iso->graph_scratch_generation(0);
                        iso->reserve_tc(0, tcb);
                        const uint64_t tc_g1 = iso->graph_scratch_generation(0);
                        iso->graph_begin(il);
                        const bool tc_route_hit = iso->moe_pf_up(il, tc_moe);
                        const int g_tc = iso->graph_end(il);
                        iso->graph_launch(il, g_tc);
                        iso->sync(il);
                        iso->reserve_tc(0, q4_tc_budget{});
                        const uint64_t tc_g2 = iso->graph_scratch_generation(0);
                        bool stale_tc_threw = false;
                        try { iso->graph_launch(il, g_tc); } catch (...) { stale_tc_threw = true; }
                        iso->graph_free(g_tc);
                        iso->release(0, d_tcw, q4_mem::device);
                        iso->release(0, d_tcx, q4_mem::device);
                        iso->release(0, d_tcy, q4_mem::device);
                        iso->release(0, d_tcb, q4_mem::device);
                        iso->release(0, d_tct, q4_mem::device);
                        iso->release(0, d_tcptrs, q4_mem::device);
                        if (!(tc_g1 > tc_g0) || (is_hip && !tc_route_hit) || !(tc_g2 > tc_g1) || !stale_tc_threw) {
                            std::printf("    [5g syncQ] a4 tc g0=%" PRIu64 " g1=%" PRIu64 " g2=%" PRIu64 " route=%d thr=%d\n",
                                        tc_g0, tc_g1, tc_g2, tc_route_hit ? 1 : 0, stale_tc_threw ? 1 : 0);
                            sync_fail_quarantine_ok = false;
                        }
                    }

                    // (a5) N1.5 / P1.5: Independent NATIVE replay check directly on raw tbl_iso C ABI
                    //      (bypassing Client completely!) proving q4g_ctx itself rejects stale graph replay!
                    if (tbl_iso->create != nullptr && tbl_iso->destroy != nullptr &&
                        tbl_iso->graph_begin != nullptr && tbl_iso->graph_end != nullptr &&
                        tbl_iso->graph_launch != nullptr && tbl_iso->graph_free != nullptr &&
                        tbl_iso->reserve_fast != nullptr && tbl_iso->alloc != nullptr &&
                        tbl_iso->release != nullptr && tbl_iso->fill != nullptr) {
                        void * raw_ctx = nullptr;
                        int32_t raw_dev = di.index;
                        maya_backend_error rerr = tbl_iso->create(&raw_dev, 1u, 0u, &raw_ctx);
                        if (rerr == nullptr && raw_ctx != nullptr) {
                            void * rbuf = nullptr;
                            rerr = tbl_iso->alloc(raw_ctx, 0, 256u, (uint8_t) q4_mem::device, &rbuf);
                            int32_t rg = -1;
                            bool native_ok = (rerr == nullptr && rbuf != nullptr);
                            if (native_ok) native_ok = (tbl_iso->reserve_fast(raw_ctx, 0, 1024u) == nullptr);
                            if (native_ok) native_ok = (tbl_iso->graph_begin(raw_ctx, &il) == nullptr);
                            if (native_ok) native_ok = (tbl_iso->fill(raw_ctx, &il, rbuf, 0, 256u) == nullptr);
                            if (native_ok) native_ok = (tbl_iso->graph_end(raw_ctx, &il, &rg) == nullptr && rg >= 0);
                            if (native_ok) native_ok = (tbl_iso->graph_launch(raw_ctx, &il, rg) == nullptr);
                            if (native_ok) native_ok = (tbl_iso->sync(raw_ctx, &il) == nullptr);
                            if (native_ok) native_ok = (tbl_iso->reserve_fast(raw_ctx, 0, 4096u) == nullptr);
                            // Native q4g_ctx MUST reject stale replay on its own without Client!
                            const maya_backend_error stale_native_err =
                                native_ok ? tbl_iso->graph_launch(raw_ctx, &il, rg) : nullptr;
                            if (rg >= 0) (void) tbl_iso->graph_free(raw_ctx, rg);
                            if (rbuf != nullptr) (void) tbl_iso->release(raw_ctx, 0, rbuf, (uint8_t) q4_mem::device);
                            tbl_iso->destroy(raw_ctx);
                            if (!native_ok || stale_native_err == nullptr) {
                                std::printf("    [5g syncQ] a5 native_replay ok=%d err=%s\n",
                                            native_ok ? 1 : 0, stale_native_err ? stale_native_err : "<null>");
                                sync_fail_quarantine_ok = false;
                            }
                        } else {
                            sync_fail_quarantine_ok = false;
                        }
                    }
                }

                // (b) Capture a REAL FITQ mm graph, then trip reserve_fitq sync failure via ScopedEnvVar ->
                //     subsequent reserve_fitq, identical FITQ mm, AND captured graph_launch MUST ALL throw!
                int g_pre_fail = -1;
                if (iso->info(0).graphs) {
                    iso->graph_begin(il);
                    iso->mm(il, qmm);
                    g_pre_fail = iso->graph_end(il);
                    iso->graph_launch(il, g_pre_fail);
                    iso->sync(il);
                }
                const uint64_t iso_g0 = iso->fitq_scratch_generation(0);
                bool threw_sync = false;
                {
                    ScopedEnvVar env_sf("MAYA_TEST_FITQ_RESERVE_SYNC_FAIL", "1");
                    try {
                        iso->reserve_fitq(0, 1u << 22);
                    } catch (...) {
                        threw_sync = true;
                    }
                }
                const uint64_t iso_g1 = iso->fitq_scratch_generation(0);
                bool threw_after_res = false, threw_after_mm = false, threw_after_graph = (g_pre_fail < 0);
                try { iso->reserve_fitq(0, 1u << 22); } catch (...) { threw_after_res = true; }
                try { iso->mm(il, qmm); } catch (...) { threw_after_mm = true; }
                if (g_pre_fail >= 0) {
                    try { iso->graph_launch(il, g_pre_fail); } catch (...) { threw_after_graph = true; }
                    iso->graph_free(g_pre_fail);
                }
                iso->release(0, d_q8w, q4_mem::device);
                iso->release(0, mw, q4_mem::device);
                iso->release(0, md, q4_mem::device);
                iso->release(0, mx, q4_mem::device);
                iso->release(0, my, q4_mem::device);
                if (!threw_sync || !(iso_g1 > iso_g0) || !threw_after_res || !threw_after_mm || !threw_after_graph) {
                    std::printf("    [5g syncQ] b sync=%d g0=%" PRIu64 " g1=%" PRIu64 " res=%d mm=%d gr=%d\n",
                                threw_sync ? 1 : 0, iso_g0, iso_g1, threw_after_res ? 1 : 0, threw_after_mm ? 1 : 0, threw_after_graph ? 1 : 0);
                    sync_fail_quarantine_ok = false;
                }

                // (c) Client with matching ABI table whose fitq_scratch_generation OR graph_scratch_generation is null:
                //     MUST disable info(0).graphs and reject graph_begin!
                for (int which_null = 0; which_null < 2; ++which_null) {
                    maya_backend_ops_v1 tbl_nogen = *tbl_iso;
                    if (which_null == 0) tbl_nogen.fitq_scratch_generation  = nullptr;
                    else                 tbl_nogen.graph_scratch_generation = nullptr;
                    std::unique_ptr<q4_dev_ops> c_nogen = q4::open_backend(&tbl_nogen, iso_opts);
                    bool nogen_graph_threw = false;
                    try { c_nogen->graph_begin(il); } catch (...) { nogen_graph_threw = true; }
                    if (c_nogen->info(0).graphs || !nogen_graph_threw) {
                        std::printf("    [5g syncQ] c which=%d gr=%d thr=%d\n", which_null, c_nogen->info(0).graphs ? 1 : 0, nogen_graph_threw ? 1 : 0);
                        sync_fail_quarantine_ok = false;
                    }
                }

                // (d) Mixed client (open_mixed): graphs disabled, graph_begin throws, AND growing dev 0 alone
                //     leaves dev 1 unchanged (and vice versa) for both fitq and graph scratch generations!
                q4::gpu_backend_options mix_opts{};
                mix_opts.devices = {di.index, di.index};
                std::unique_ptr<q4_dev_ops> mix = q4::open_mixed(tbl_iso, tbl_iso, mix_opts);
                bool mix_graph_threw = false;
                try { mix->graph_begin(il); } catch (...) { mix_graph_threw = true; }
                const uint64_t mf0_0 = mix->fitq_scratch_generation(0), mf1_0 = mix->fitq_scratch_generation(1);
                const uint64_t ms0_0 = mix->graph_scratch_generation(0), ms1_0 = mix->graph_scratch_generation(1);
                mix->reserve_fitq(0, 1u << 18);
                const uint64_t mf0_1 = mix->fitq_scratch_generation(0), mf1_1 = mix->fitq_scratch_generation(1);
                const uint64_t ms0_1 = mix->graph_scratch_generation(0), ms1_1 = mix->graph_scratch_generation(1);
                mix->reserve_fitq(1, 1u << 18);
                const uint64_t mf0_2 = mix->fitq_scratch_generation(0), mf1_2 = mix->fitq_scratch_generation(1);
                const uint64_t ms0_2 = mix->graph_scratch_generation(0), ms1_2 = mix->graph_scratch_generation(1);
                if (mix->info(0).graphs || mix->info(1).graphs || !mix_graph_threw ||
                    !(mf0_1 > mf0_0 && mf1_1 == mf1_0 && ms0_1 > ms0_0 && ms1_1 == ms1_0) ||
                    !(mf0_2 == mf0_1 && mf1_2 > mf1_1 && ms0_2 == ms0_1 && ms1_2 > ms1_1)) {
                    std::printf("    [5g syncQ] d mix mf=(%" PRIu64 ",%" PRIu64 ")->(%" PRIu64 ",%" PRIu64 ")->(%" PRIu64 ",%" PRIu64 ") ms=(%" PRIu64 ",%" PRIu64 ")->(%" PRIu64 ",%" PRIu64 ")->(%" PRIu64 ",%" PRIu64 ")\n",
                                mf0_0, mf1_0, mf0_1, mf1_1, mf0_2, mf1_2, ms0_0, ms1_0, ms0_1, ms1_1, ms0_2, ms1_2);
                    sync_fail_quarantine_ok = false;
                }
            } catch (const std::exception & ex) {
                std::printf("    [5g syncQ] caught ex: %s\n", ex.what());
                sync_fail_quarantine_ok = false;
            } catch (...) {
                std::printf("    [5g syncQ] caught unknown\n");
                sync_fail_quarantine_ok = false;
            }
        }
        const int NIN = 64, NFF = 128, NE = 2, T = 1, K = 2;
        const size_t stream_b = (size_t) (2 * NFF) * (size_t) NIN;
        const size_t srow_b   = (size_t) (2 * NFF) * sizeof(uint16_t);
        const size_t slice_b  = ((stream_b + srow_b + 63u) & ~63u);

        const bool use_cuda_imma_repack = (!is_hip && di.cc >= 80);
        auto pack_plain8_nonuniform = [&](int rows, int cols, uint32_t seed,
                                          std::vector<uint8_t> & out_slice,
                                          std::vector<float> & out_w_f32) {
            const size_t sb = (size_t) rows * (size_t) cols;
            const size_t sr = (size_t) rows * sizeof(uint16_t);
            const size_t tot = ((sb + sr + 63u) & ~63u);
            out_slice.assign(tot, 0u);
            out_w_f32.assign((size_t) rows * (size_t) cols, 0.0f);
            for (int r = 0; r < rows; ++r) {
                const float s_val = 0.0625f + 0.015625f * (float) ((r + seed) % 7u);
                const uint16_t s16 = f32_to_f16(s_val);
                const float s_eff = f16_to_f32(s16);
                std::memcpy(out_slice.data() + sb + (size_t) r * 2u, &s16, 2u);
                for (int c = 0; c < cols; ++c) {
                    const int qv = (int) (((r * 7u + c * 3u + seed) % 11u)) - 5;  // [-5..+5], genuine non-uniform!
                    const uint8_t b = (uint8_t) (128 + qv);
                    out_w_f32[(size_t) r * cols + c] = (float) qv * s_eff;
                    if (use_cuda_imma_repack && (rows % 128) == 0 && (cols % 64) == 0) {
                        const int raw_sb = r >> 7;
                        const int lr = r & 127;
                        const int g = lr >> 4;
                        const int row16 = lr & 15;
                        const int ks64 = c >> 6;
                        const int t16 = (c & 63) >> 4;
                        const int b16 = c & 15;
                        const int lane = (g << 2) | t16;
                        const int idx = (row16 << 5) | lane;
                        const size_t off = ((size_t) raw_sb * (size_t) (cols >> 6) + (size_t) ks64) * 16u * 512u +
                                           (size_t) idx * 16u + (size_t) b16;
                        out_slice[off] = b;
                    } else {
                        out_slice[(size_t) r * cols + c] = b;
                    }
                }
            }
        };

        std::vector<uint8_t> h_slice, h_dn_slice;
        std::vector<float>   w_gu_f32, w_dn_f32;
        pack_plain8_nonuniform(2 * NFF, NIN, 1u, h_slice, w_gu_f32);
        pack_plain8_nonuniform(NIN, NFF, 5u, h_dn_slice, w_dn_f32);
        const size_t dn_stream_b = (size_t) NIN * (size_t) NFF;
        const size_t dn_slice_b  = h_dn_slice.size();

        void * d_gu_slice = ops.alloc(dev_idx, slice_b, q4_mem::device);
        void * d_dn_slice = ops.alloc(dev_idx, dn_slice_b, q4_mem::device);
        ops.copy(l_fast, d_gu_slice, h_slice.data(), slice_b);
        ops.copy(l_fast, d_dn_slice, h_dn_slice.data(), dn_slice_b);

        // Expert 0 present (16B-aligned), Expert 1 absent (nullptr).
        const uint8_t * h_gu_ptrs[2] = {static_cast<const uint8_t *>(d_gu_slice), nullptr};
        const uint8_t * h_dn_ptrs[2] = {static_cast<const uint8_t *>(d_dn_slice), nullptr};
        void * d_gu_ptrs = ops.alloc(dev_idx, sizeof(h_gu_ptrs), q4_mem::device);
        void * d_dn_ptrs = ops.alloc(dev_idx, sizeof(h_dn_ptrs), q4_mem::device);
        ops.copy(l_fast, d_gu_ptrs, h_gu_ptrs, sizeof(h_gu_ptrs));
        ops.copy(l_fast, d_dn_ptrs, h_dn_ptrs, sizeof(h_dn_ptrs));

        q4_fitq_slice_desc sd_gu[2]{};
        for (int e = 0; e < NE; ++e) {
            sd_gu[e].off_streams   = 0;
            sd_gu[e].off_s_row     = stream_b;
            sd_gu[e].off_out_signs = UINT64_MAX;
            sd_gu[e].unit          = 1.0f;
            sd_gu[e].centre256     = 32768;
            sd_gu[e].rot_in        = 1;
            sd_gu[e].rot_out       = 1;
            sd_gu[e].raw_n_out     = 2 * NFF;
            sd_gu[e].code          = -1;
            sd_gu[e].repacked      = 1;
        }
        q4_fitq_slice_desc sd_dn[2]{};
        for (int e = 0; e < NE; ++e) {
            sd_dn[e]           = sd_gu[e];
            sd_dn[e].off_s_row = dn_stream_b;
            sd_dn[e].raw_n_out = NIN;
            sd_dn[e].repacked  = (NIN >= 128) ? 1 : 0;
        }
        void * d_sd_gu = ops.alloc(dev_idx, sizeof(sd_gu) + 16u, q4_mem::device);
        void * d_sd_dn = ops.alloc(dev_idx, sizeof(sd_dn), q4_mem::device);
        ops.copy(l_fast, d_sd_gu, sd_gu, sizeof(sd_gu));
        ops.copy(l_fast, d_sd_dn, sd_dn, sizeof(sd_dn));

        std::vector<float> hx((size_t) T * NIN);
        for (int c = 0; c < NIN; ++c) hx[c] = 0.2f + 0.03f * (float) ((c * 5) % 13) - 0.15f;
        std::vector<int32_t> hsel = {0, 1};
        std::vector<float>   hwts = {1.0f, 1.0f};
        std::vector<float>   hsh((size_t) T * NIN, 0.0f);
        void * dx    = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
        void * dsel  = ops.alloc(dev_idx, hsel.size() * sizeof(int32_t), q4_mem::device);
        void * dwts  = ops.alloc(dev_idx, hwts.size() * sizeof(float), q4_mem::device);
        void * dsh   = ops.alloc(dev_idx, hsh.size() * sizeof(float), q4_mem::device);
        void * dact  = ops.alloc(dev_idx, (size_t) T * K * 2 * NFF * sizeof(float), q4_mem::device);
        void * dlane = ops.alloc(dev_idx, (size_t) T * K * NIN * sizeof(float), q4_mem::device);
        void * dout  = ops.alloc(dev_idx, (size_t) T * NIN * sizeof(float), q4_mem::device);
        ops.copy(l_fast, dx, hx.data(), hx.size() * sizeof(float));
        ops.copy(l_fast, dsel, hsel.data(), hsel.size() * sizeof(int32_t));
        ops.copy(l_fast, dwts, hwts.data(), hwts.size() * sizeof(float));
        ops.copy(l_fast, dsh, hsh.data(), hsh.size() * sizeof(float));
        ops.fill(l_fast, dact, 0, (size_t) T * K * 2 * NFF * sizeof(float));
        ops.fill(l_fast, dlane, 0, (size_t) T * K * NIN * sizeof(float));

        q4_wdesc w_gu{};
        w_gu.data           = nullptr;  // N0.1: repacked expert weights have data==nullptr, experts!=nullptr!
        w_gu.experts        = static_cast<const uint8_t * const *>(d_gu_ptrs);
        w_gu.type           = q4::T_FITQ;
        w_gu.n_in           = NIN;
        w_gu.n_out          = 2 * NFF;
        w_gu.fitq           = static_cast<const q4_fitq_slice_desc *>(d_sd_gu);
        w_gu.fitq_rot_in    = 1;
        w_gu.fitq_rot_out   = 1;
        w_gu.fitq_code_mask = 1;
        w_gu.fitq_dom_code  = -1;
        w_gu.fitq_repacked  = 1;

        q4_wdesc w_dn       = w_gu;
        w_dn.experts        = static_cast<const uint8_t * const *>(d_dn_ptrs);
        w_dn.n_in           = NFF;
        w_dn.n_out          = NIN;
        w_dn.fitq           = static_cast<const q4_fitq_slice_desc *>(d_sd_dn);
        w_dn.fitq_repacked  = (NIN >= 128) ? 1 : 0;

        q4a_moe ma{};
        ma.gate_up  = w_gu;
        ma.down     = w_dn;
        ma.cur      = static_cast<const float *>(dx);
        ma.ldx      = NIN;
        ma.T        = T;
        ma.sel      = static_cast<const int32_t *>(dsel);
        ma.lsel     = K;
        ma.k0       = K;
        ma.k_il     = K;
        ma.wts      = static_cast<const float *>(dwts);
        ma.lwt      = K;
        ma.act      = static_cast<float *>(dact);
        ma.lda      = 2 * NFF;
        ma.lane     = static_cast<float *>(dlane);
        ma.ldlane   = NIN;
        ma.sh       = static_cast<const float *>(dsh);
        ma.ldh      = NIN;
        ma.out      = static_cast<float *>(dout);
        ma.ldo      = NIN;
        ma.n_ff     = NFF;
        ma.n_embd   = NIN;
        ma.n_expert = NE;

        bool expert_ok = true;
        try {
            ops.moe_up(l_fast, ma);
            ops.moe_down(l_fast, ma);
            ops.sync(l_fast);
        } catch (...) {
            expert_ok = false;
        }
        std::vector<float> hout(NIN, 0.0f);
        ops.copy(l_fast, hout.data(), dout, hout.size() * sizeof(float));
        ops.sync(l_fast);
        // Exact CPU reference for expert 0 (expert 1 is absent -> 0 contribution).
        std::vector<float> cpu_act(NFF, 0.0f), cpu_out(NIN, 0.0f);
        for (int r = 0; r < NFF; ++r) {
            double g = 0.0, u = 0.0;
            for (int c = 0; c < NIN; ++c) {
                g += (double) w_gu_f32[(size_t) r * NIN + c] * (double) hx[c];
                u += (double) w_gu_f32[(size_t) (r + NFF) * NIN + c] * (double) hx[c];
            }
            const double silu_g = g / (1.0 + std::exp(-g));
            cpu_act[r] = (float) (silu_g * u);
        }
        for (int r = 0; r < NIN; ++r) {
            double s = 0.0;
            for (int c = 0; c < NFF; ++c) s += (double) w_dn_f32[(size_t) r * NFF + c] * (double) cpu_act[c];
            cpu_out[r] = (float) s;
        }
        const Metrics m_fitq_exp = compare(hout, cpu_out, (size_t) NIN);
        if (m_fitq_exp.non_fin != 0 || m_fitq_exp.cos < 0.995 || m_fitq_exp.max_abs > 5e-1) expert_ok = false;

        // Misaligned w.fitq (+4 bytes, violating alignof(q4_fitq_slice_desc)==8) MUST throw!
        bool misalign_threw = false;
        q4a_moe ma_bad = ma;
        ma_bad.gate_up.fitq = reinterpret_cast<const q4_fitq_slice_desc *>(
            static_cast<const uint8_t *>(d_sd_gu) + 4u);
        try { ops.moe_up(l_fast, ma_bad); } catch (...) { misalign_threw = true; }

        // Dense FITQ with data==nullptr MUST throw!
        bool dense_null_threw = false;
        q4a_mm dm{};
        dm.w = w_gu;
        dm.w.experts = nullptr;
        dm.w.data    = nullptr;
        dm.x = static_cast<const float *>(dx); dm.ldx = NIN;
        dm.y = static_cast<float *>(dact); dm.ldy = 2 * NFF; dm.T = 1;
        try { ops.mm(l_fast, dm); } catch (...) { dense_null_threw = true; }

        // F1.1 + G1.1 + P1.11:
        //   1) Guarded split q4_epi_scale_silu_lo varying ONE field at a time + V100 scratch convention;
        //   2) G1.1 q4_epi_hc_combine (equal/smaller/larger widths, short ldy, null/alias, non-HIP refusal);
        //   3) P1.11 grouped FITQ max_experts == 0 refusal & OOB e == NE with legal slot sentinel preservation!
        bool split_epi_ok = true;
        bool g11_hc_ok    = true;
        bool p111_fitq_ok = true;
        {
            const int SN = 16, SK = 64, ST = 2, NLO = 12, LDY1 = 12, LDY2 = 4;
            const size_t s_strm = (size_t) SN * (size_t) SK;
            const size_t s_srow = (size_t) SN * sizeof(uint16_t);
            const size_t s_tot  = ((s_strm + s_srow + 63u) & ~63u);
            std::vector<uint8_t> h_sw(s_tot, 0u);
            std::vector<float>   h_sw_f((size_t) SN * SK, 0.0f);
            for (int r = 0; r < SN; ++r) {
                const float sv = 0.125f + 0.03125f * (float) (r % 5);
                const uint16_t s16 = f32_to_f16(sv);
                const float se = f16_to_f32(s16);
                std::memcpy(h_sw.data() + s_strm + (size_t) r * 2u, &s16, 2u);
                for (int c = 0; c < SK; ++c) {
                    const int qv = ((r * 5 + c * 3) % 9) - 4;
                    h_sw[(size_t) r * SK + c] = (uint8_t) (128 + qv);
                    h_sw_f[(size_t) r * SK + c] = (float) qv * se;
                }
            }
            q4_fitq_slice_desc sd_sp{};
            sd_sp.off_streams = 0; sd_sp.off_s_row = s_strm; sd_sp.off_out_signs = UINT64_MAX;
            sd_sp.unit = 1.0f; sd_sp.centre256 = 32768; sd_sp.rot_in = 1; sd_sp.rot_out = 1;
            sd_sp.raw_n_out = SN; sd_sp.code = -1; sd_sp.repacked = 0;
            std::vector<float> hsx((size_t) ST * SK);
            for (size_t i = 0; i < hsx.size(); ++i) hsx[i] = 0.25f * std::sin((float) (i + 1));

            const size_t guard_f = 32u;
            const size_t y1_cap  = (size_t) ST * SN + guard_f;
            const size_t y2_cap  = (size_t) ST * SN + guard_f;
            void * d_sw  = ops.alloc(dev_idx, s_tot, q4_mem::device);
            void * d_ssd = ops.alloc(dev_idx, sizeof(sd_sp), q4_mem::device);
            void * d_sx  = ops.alloc(dev_idx, hsx.size() * sizeof(float), q4_mem::device);
            void * d_sy1 = ops.alloc(dev_idx, y1_cap * sizeof(float), q4_mem::device);
            void * d_sy2 = ops.alloc(dev_idx, y2_cap * sizeof(float), q4_mem::device);
            ops.copy(l_fast, d_sw, h_sw.data(), s_tot);
            ops.copy(l_fast, d_ssd, &sd_sp, sizeof(sd_sp));
            ops.copy(l_fast, d_sx, hsx.data(), hsx.size() * sizeof(float));

            q4a_mm sm{};
            sm.w.data           = static_cast<const uint8_t *>(d_sw);
            sm.w.type           = q4::T_FITQ;
            sm.w.n_in           = SK;
            sm.w.n_out          = SN;
            sm.w.fitq           = static_cast<const q4_fitq_slice_desc *>(d_ssd);
            sm.w.fitq_rot_in    = 1;
            sm.w.fitq_rot_out   = 1;
            sm.w.fitq_code_mask = 1;
            sm.w.fitq_dom_code  = -1;
            sm.x                = static_cast<const float *>(d_sx);
            sm.ldx              = SK;
            sm.y                = static_cast<float *>(d_sy1);
            sm.ldy              = LDY1;
            sm.y2               = static_cast<float *>(d_sy2);
            sm.ldy2             = LDY2;
            sm.T                = ST;
            sm.epi              = q4_epi_scale_silu_lo;
            sm.alpha            = 0.5f;
            sm.n_lo             = NLO;

            std::vector<float> ref_y1((size_t) ST * LDY1, 0.0f), ref_y2((size_t) ST * LDY2, 0.0f);
            for (int t = 0; t < ST; ++t) {
                for (int r = 0; r < SN; ++r) {
                    double d = 0.0;
                    for (int c = 0; c < SK; ++c) d += (double) h_sw_f[(size_t) r * SK + c] * (double) hsx[(size_t) t * SK + c];
                    const double v = d * 0.5;
                    if (r < NLO) ref_y1[(size_t) t * LDY1 + r] = (float) (v / (1.0 + std::exp(-v)));
                    else         ref_y2[(size_t) t * LDY2 + (r - NLO)] = (float) v;
                }
            }
            const float g_sent = -654.0f;
            const std::vector<float> guard1(y1_cap, g_sent), guard2(y2_cap, g_sent);
            for (const q4_launch & l_cur : {l_fast, l_rep}) {
                ops.copy(l_cur, d_sy1, guard1.data(), y1_cap * sizeof(float));
                ops.copy(l_cur, d_sy2, guard2.data(), y2_cap * sizeof(float));
                try {
                    ops.mm(l_cur, sm);
                    ops.sync(l_cur);
                } catch (...) {
                    split_epi_ok = false;
                }
                std::vector<float> gy1(y1_cap), gy2(y2_cap);
                ops.copy(l_cur, gy1.data(), d_sy1, y1_cap * sizeof(float));
                ops.copy(l_cur, gy2.data(), d_sy2, y2_cap * sizeof(float));
                ops.sync(l_cur);
                std::vector<float> gy1_sub(gy1.begin(), gy1.begin() + (size_t) ST * LDY1);
                std::vector<float> gy2_sub(gy2.begin(), gy2.begin() + (size_t) ST * LDY2);
                const Metrics m1 = compare(gy1_sub, ref_y1, (size_t) ST * LDY1);
                const Metrics m2 = compare(gy2_sub, ref_y2, (size_t) ST * LDY2);
                if (m1.non_fin || m2.non_fin || m1.max_abs > 5e-2 || m2.max_abs > 5e-2) split_epi_ok = false;
                for (size_t i = (size_t) ST * LDY1; i < y1_cap; ++i) if (gy1[i] != g_sent) split_epi_ok = false;
                for (size_t i = (size_t) ST * LDY2; i < y2_cap; ++i) if (gy2[i] != g_sent) split_epi_ok = false;

                // Vary ONE field at a time with full guard space: ldy=11, ldy2=1, n_lo=0, n_lo=SN -> ALL throw!
                auto must_throw_mm = [&](const q4a_mm & bad) {
                    bool threw = false;
                    try { ops.mm(l_cur, bad); } catch (...) { threw = true; }
                    if (!threw) split_epi_ok = false;
                };
                q4a_mm bad_ldy1 = sm; bad_ldy1.ldy  = NLO - 1; must_throw_mm(bad_ldy1);
                q4a_mm bad_ldy2 = sm; bad_ldy2.ldy2 = 1;       must_throw_mm(bad_ldy2);
                q4a_mm bad_nlo0 = sm; bad_nlo0.n_lo = 0;       must_throw_mm(bad_nlo0);
                q4a_mm bad_nloN = sm; bad_nloN.n_lo = SN;      must_throw_mm(bad_nloN);

                // V100 scratch convention (N1.5): real V100 geometry N=128, K=256, n_lo=12, rot_out=1,
                // epi == q4_epi_none with y2 != nullptr and ldy2 == 0 MUST succeed AND match CPU reference!
                {
                    const int VN = 128, VK = 256;
                    const size_t vs_strm = (size_t) VN * (size_t) VK;
                    const size_t vs_srow = (size_t) VN * sizeof(uint16_t);
                    const size_t vs_tot  = ((vs_strm + vs_srow + 63u) & ~63u);
                    std::vector<uint8_t> h_vw(vs_tot, 128u);
                    const uint16_t v_s16 = f32_to_f16(0.125f);
                    const float    v_sf  = f16_to_f32(v_s16);
                    for (int r = 0; r < VN; ++r) {
                        std::memcpy(h_vw.data() + vs_strm + (size_t) r * 2u, &v_s16, 2u);
                        for (int c = 0; c < VK; ++c) {
                            h_vw[(size_t) r * VK + c] = (uint8_t) (128 + ((r * 3 + c) % 7) - 3);
                        }
                    }
                    std::vector<float> h_vx(VK, 0.0f);
                    for (int c = 0; c < VK; ++c) h_vx[c] = 0.2f * std::sin((float) (c + 1));
                    std::vector<float> ref_vy(VN, 0.0f);
                    for (int r = 0; r < VN; ++r) {
                        double acc = 0.0;
                        for (int c = 0; c < VK; ++c) {
                            const double wv = ((double) h_vw[(size_t) r * VK + c] - 128.0) * (double) v_sf;
                            acc += wv * (double) h_vx[c];
                        }
                        ref_vy[r] = (float) acc;
                    }
                    q4_fitq_slice_desc vsd{};
                    vsd.off_streams = 0; vsd.off_s_row = vs_strm; vsd.off_out_signs = UINT64_MAX;
                    vsd.unit = 1.0f; vsd.centre256 = 32768; vsd.rot_in = 1; vsd.rot_out = 1;
                    vsd.raw_n_out = VN; vsd.code = -1; vsd.repacked = 0;
                    void * d_vw  = ops.alloc(dev_idx, vs_tot, q4_mem::device);
                    void * d_vsd = ops.alloc(dev_idx, sizeof(vsd), q4_mem::device);
                    void * d_vx  = ops.alloc(dev_idx, (size_t) VK * sizeof(float), q4_mem::device);
                    void * d_vy  = ops.alloc(dev_idx, (size_t) VN * sizeof(float), q4_mem::device);
                    void * d_vy2 = ops.alloc(dev_idx, 256u, q4_mem::device);
                    ops.copy(l_cur, d_vw, h_vw.data(), vs_tot);
                    ops.copy(l_cur, d_vsd, &vsd, sizeof(vsd));
                    ops.copy(l_cur, d_vx, h_vx.data(), (size_t) VK * sizeof(float));
                    q4a_mm v100{};
                    v100.w.data = static_cast<const uint8_t *>(d_vw); v100.w.type = q4::T_FITQ;
                    v100.w.n_in = VK; v100.w.n_out = VN;
                    v100.w.fitq = static_cast<const q4_fitq_slice_desc *>(d_vsd);
                    v100.w.fitq_rot_in = 1; v100.w.fitq_rot_out = 1; v100.w.fitq_code_mask = 1; v100.w.fitq_dom_code = -1;
                    v100.x = static_cast<const float *>(d_vx); v100.ldx = VK;
                    v100.y = static_cast<float *>(d_vy); v100.ldy = VN;
                    v100.y2 = static_cast<float *>(d_vy2); v100.ldy2 = 0;
                    v100.T = 1; v100.epi = q4_epi_none; v100.n_lo = 12;
                    try {
                        ops.mm(l_cur, v100);
                        ops.sync(l_cur);
                        std::vector<float> got_vy(VN, 0.0f);
                        ops.copy(l_cur, got_vy.data(), d_vy, (size_t) VN * sizeof(float));
                        ops.sync(l_cur);
                        const Metrics mv100 = compare(got_vy, ref_vy, (size_t) VN);
                        if (mv100.non_fin != 0 || mv100.rel_l2 > 5e-2 || mv100.max_abs > 5e-2) {
                            split_epi_ok = false;
                        }
                    } catch (...) {
                        split_epi_ok = false;
                    }
                    ops.release(dev_idx, d_vw, q4_mem::device);
                    ops.release(dev_idx, d_vsd, q4_mem::device);
                    ops.release(dev_idx, d_vx, q4_mem::device);
                    ops.release(dev_idx, d_vy, q4_mem::device);
                    ops.release(dev_idx, d_vy2, q4_mem::device);
                }
            }

            // G1.1: Dense FITQ with untiled cols != nullptr (T = 1, cols[0] = 1 OOB!) on BOTH canonical
            // (l_rep) and fast (l_fast) paths MUST NOT read/write past row 0 (canary rows untouched)!
            {
                const int32_t oob_c[1] = {1};
                void * d_oob_c = ops.alloc(dev_idx, sizeof(oob_c), q4_mem::device);
                ops.copy(l_fast, d_oob_c, oob_c, sizeof(oob_c));
                const float c_sent = -333.0f;
                const std::vector<float> y_can((size_t) 3 * SN, c_sent);
                void * d_ycan = ops.alloc(dev_idx, y_can.size() * sizeof(float), q4_mem::device);
                q4a_mm d_oob = sm;
                d_oob.T = 1; d_oob.epi = q4_epi_none; d_oob.y2 = nullptr; d_oob.ldy2 = 0; d_oob.n_lo = 0;
                d_oob.y = static_cast<float *>(d_ycan); d_oob.ldy = SN;
                d_oob.cols = static_cast<const int32_t *>(d_oob_c);
                for (const q4_launch & l_cur : {l_rep, l_fast}) {
                    ops.copy(l_cur, d_ycan, y_can.data(), y_can.size() * sizeof(float));
                    ops.mm(l_cur, d_oob);
                    ops.sync(l_cur);
                    std::vector<float> got_c(y_can.size(), 0.0f);
                    ops.copy(l_cur, got_c.data(), d_ycan, got_c.size() * sizeof(float));
                    ops.sync(l_cur);
                    if (got_c != y_can) g11_hc_ok = false;
                }
                ops.release(dev_idx, d_oob_c, q4_mem::device);
                ops.release(dev_idx, d_ycan, q4_mem::device);
            }

            // G1.1: Paired FITQ mm_multi (K=2048, N=128, rot_in=2048, rot_out=128, T=1):
            //   1) Valid pair control matches single-op reference;
            //   2) Invalid pair operand (null col_scale for q4_epi_col OR invalid HC / short backing)
            //      MUST throw BEFORE pair kernel launch (poisoned a[0].y stays untouched at sentinel!).
            {
                const int PK = 2048, PN = 128;
                const size_t p_strm = (size_t) PN * (size_t) PK;
                const size_t p_srow = (size_t) PN * sizeof(uint16_t);
                const size_t p_tot  = ((p_strm + p_srow + 63u) & ~63u);
                std::vector<uint8_t> h_pw(p_tot, 128u);
                const uint16_t p_s16 = f32_to_f16(0.0625f);
                for (int r = 0; r < PN; ++r) {
                    std::memcpy(h_pw.data() + p_strm + (size_t) r * 2u, &p_s16, 2u);
                    for (int c = 0; c < PK; ++c) h_pw[(size_t) r * PK + c] = (uint8_t) (128 + ((r * 3 + c) % 7) - 3);
                }
                q4_fitq_slice_desc psd{};
                psd.off_streams = 0; psd.off_s_row = p_strm; psd.off_out_signs = UINT64_MAX;
                psd.unit = 1.0f; psd.centre256 = 32768; psd.rot_in = PK; psd.rot_out = PN;
                psd.raw_n_out = PN; psd.code = -1; psd.repacked = 0;
                std::vector<float> h_px(PK, 0.0f);
                for (int c = 0; c < PK; ++c) h_px[c] = 0.1f * std::cos((float) (c + 1));
                void * d_pw  = ops.alloc(dev_idx, p_tot, q4_mem::device);
                void * d_psd = ops.alloc(dev_idx, sizeof(psd), q4_mem::device);
                void * d_px  = ops.alloc(dev_idx, (size_t) PK * sizeof(float), q4_mem::device);
                void * d_py0 = ops.alloc(dev_idx, (size_t) PN * sizeof(float), q4_mem::device);
                void * d_py1 = ops.alloc(dev_idx, (size_t) PN * sizeof(float), q4_mem::device);
                void * d_pref = ops.alloc(dev_idx, (size_t) PN * sizeof(float), q4_mem::device);
                ops.copy(l_fast, d_pw, h_pw.data(), p_tot);
                ops.copy(l_fast, d_psd, &psd, sizeof(psd));
                ops.copy(l_fast, d_px, h_px.data(), (size_t) PK * sizeof(float));

                q4a_mm p0{};
                p0.w.data = static_cast<const uint8_t *>(d_pw); p0.w.type = q4::T_FITQ;
                p0.w.n_in = PK; p0.w.n_out = PN;
                p0.w.fitq = static_cast<const q4_fitq_slice_desc *>(d_psd);
                p0.w.fitq_rot_in = PK; p0.w.fitq_rot_out = PN; p0.w.fitq_code_mask = 1; p0.w.fitq_dom_code = -1;
                p0.x = static_cast<const float *>(d_px); p0.ldx = PK;
                p0.y = static_cast<float *>(d_py0); p0.ldy = PN; p0.T = 1; p0.epi = q4_epi_none;
                q4a_mm p1 = p0; p1.y = static_cast<float *>(d_py1);

                // Reference single mm
                q4a_mm pref = p0; pref.y = static_cast<float *>(d_pref);
                ops.mm(l_rep, pref);
                // Valid pair mm_multi
                q4a_mm pair_ok[2] = {p0, p1};
                ops.mm_multi(l_fast, pair_ok, 2);
                ops.sync(l_fast);
                std::vector<float> hy_p0(PN), hy_p1(PN), hy_pref(PN);
                ops.copy(l_fast, hy_p0.data(), d_py0, (size_t) PN * sizeof(float));
                ops.copy(l_fast, hy_p1.data(), d_py1, (size_t) PN * sizeof(float));
                ops.copy(l_fast, hy_pref.data(), d_pref, (size_t) PN * sizeof(float));
                ops.sync(l_fast);
                const Metrics mp0 = compare(hy_p0, hy_pref, (size_t) PN), mp1 = compare(hy_p1, hy_pref, (size_t) PN);
                if (mp0.non_fin != 0 || mp0.rel_l2 > 5e-2 || mp1.non_fin != 0 || mp1.rel_l2 > 5e-2) g11_hc_ok = false;

                // Invalid operand #1 (q4_epi_col with null col_scale, AND invalid q4_epi_hc_combine):
                // MUST throw BEFORE launching pair kernel so poisoned d_py0 stays untouched!
                const std::vector<float> p_sent(PN, -919.0f);
                auto check_pair_reject = [&](const q4a_mm & bad1) {
                    ops.copy(l_fast, d_py0, p_sent.data(), p_sent.size() * sizeof(float));
                    ops.sync(l_fast);
                    q4a_mm pair_bad[2] = {p0, bad1};
                    bool threw = false;
                    try { ops.mm_multi(l_fast, pair_bad, 2); } catch (...) { threw = true; }
                    ops.sync(l_fast);
                    std::vector<float> got_p0(PN, 0.0f);
                    ops.copy(l_fast, got_p0.data(), d_py0, got_p0.size() * sizeof(float));
                    ops.sync(l_fast);
                    if (!threw || got_p0 != p_sent) g11_hc_ok = false;
                };
                q4a_mm bad_col = p1; bad_col.epi = q4_epi_col; bad_col.col_scale = nullptr;
                check_pair_reject(bad_col);
                q4a_mm bad_hc = p1; bad_hc.epi = q4_epi_hc_combine; bad_hc.n_lo = PN; bad_hc.ldy = 4 * PN;
                bad_hc.col_scale = static_cast<const float *>(d_px);  // d_py1 is undersized (PN < 4*PN)!
                check_pair_reject(bad_hc);
                // G1.1: Dense operand #1 with null w.data, aligned w.experts != nullptr, and tiles == nullptr
                // MUST be rejected BEFORE launching either operand (poisoned d_py0 untouched)!
                const uint8_t * p_exp_arr[2] = {static_cast<const uint8_t *>(d_pw), static_cast<const uint8_t *>(d_pw)};
                void * d_p_exp = ops.alloc(dev_idx, sizeof(p_exp_arr), q4_mem::device);
                ops.copy(l_fast, d_p_exp, p_exp_arr, sizeof(p_exp_arr));
                q4a_mm bad_dense_exp = p1;
                bad_dense_exp.tiles     = nullptr;
                bad_dense_exp.w.data    = nullptr;
                bad_dense_exp.w.experts = static_cast<const uint8_t * const *>(d_p_exp);
                check_pair_reject(bad_dense_exp);
                ops.release(dev_idx, d_p_exp, q4_mem::device);

                ops.release(dev_idx, d_pw, q4_mem::device);
                ops.release(dev_idx, d_psd, q4_mem::device);
                ops.release(dev_idx, d_px, q4_mem::device);
                ops.release(dev_idx, d_py0, q4_mem::device);
                ops.release(dev_idx, d_py1, q4_mem::device);
                ops.release(dev_idx, d_pref, q4_mem::device);
            }

            // G1.1: 4-stream HC combine epilogue (q4_epi_hc_combine):
            // Equal width (n_lo == SN, ldy == 4*SN) on canonical & fast paths with guarded destination;
            // smaller/larger n_lo (non-masked with wide backing), untiled gathered cols != nullptr,
            // registered BP4 head invalid q4a_mm, short ldy, null col_scale, short backing, alias -> ALL throw!
            const size_t hc_len = (size_t) ST * 4u * (size_t) SN;
            const size_t hc_cap = hc_len + 32u;
            const size_t hc_wide_cap = (size_t) ST * 4u * (size_t) (SN + 16) + 32u;
            std::vector<float> h_res(hc_cap, 0.25f);
            for (size_t i = hc_len; i < hc_cap; ++i) h_res[i] = -777.0f;
            std::vector<float> h_inj((size_t) ST * 4u);
            for (size_t i = 0; i < h_inj.size(); ++i) h_inj[i] = -0.4f + 0.3f * (float) i;
            void * d_hc_res       = ops.alloc(dev_idx, hc_cap * sizeof(float), q4_mem::device);
            void * d_hc_res_wide  = ops.alloc(dev_idx, hc_wide_cap * sizeof(float), q4_mem::device);
            void * d_hc_inj       = ops.alloc(dev_idx, h_inj.size() * sizeof(float), q4_mem::device);
            void * d_hc_res_short = ops.alloc(dev_idx, (size_t) ST * 2u * (size_t) SN * sizeof(float), q4_mem::device);
            const int32_t hc_cols[2] = {0, 1};
            void * d_hc_cols      = ops.alloc(dev_idx, sizeof(hc_cols), q4_mem::device);
            ops.copy(l_fast, d_hc_inj, h_inj.data(), h_inj.size() * sizeof(float));
            ops.copy(l_fast, d_hc_cols, hc_cols, sizeof(hc_cols));

            q4a_mm hcm = sm;
            hcm.epi       = q4_epi_hc_combine;
            hcm.y         = static_cast<float *>(d_hc_res);
            hcm.ldy       = 4 * SN;
            hcm.y2        = nullptr;
            hcm.ldy2      = 0;
            hcm.n_lo      = SN;
            hcm.col_scale = static_cast<const float *>(d_hc_inj);

            if (is_hip) {
                std::vector<float> ref_hc = h_res;
                for (int t = 0; t < ST; ++t) {
                    for (int r = 0; r < SN; ++r) {
                        double d = 0.0;
                        for (int c = 0; c < SK; ++c) {
                            d += (double) h_sw_f[(size_t) r * SK + c] * (double) hsx[(size_t) t * SK + c];
                        }
                        for (int s = 0; s < 4; ++s) {
                            const double sig = 1.0 / (1.0 + std::exp(-(double) h_inj[(size_t) t * 4u + (size_t) s]));
                            const size_t idx = (size_t) t * (size_t) (4 * SN) + (size_t) s * (size_t) SN + (size_t) r;
                            ref_hc[idx] = (float) (d * (2.0 * sig) + (double) ref_hc[idx]);
                        }
                    }
                }
                for (const q4_launch & l_cur : {l_fast, l_rep}) {
                    ops.copy(l_cur, d_hc_res, h_res.data(), hc_cap * sizeof(float));
                    try {
                        ops.mm(l_cur, hcm);
                        ops.sync(l_cur);
                    } catch (...) {
                        g11_hc_ok = false;
                    }
                    std::vector<float> got_hc(hc_cap, 0.0f);
                    ops.copy(l_cur, got_hc.data(), d_hc_res, hc_cap * sizeof(float));
                    ops.sync(l_cur);
                    const Metrics mhc = compare(std::vector<float>(got_hc.begin(), got_hc.begin() + hc_len),
                                                std::vector<float>(ref_hc.begin(), ref_hc.begin() + hc_len),
                                                hc_len);
                    if (mhc.non_fin != 0 || mhc.max_abs > 5e-2 || mhc.rel_l2 > 5e-2) g11_hc_ok = false;
                    for (size_t i = hc_len; i < hc_cap; ++i) if (got_hc[i] != -777.0f) g11_hc_ok = false;

                    auto must_throw_hc = [&](const q4a_mm & bad) {
                        bool threw = false;
                        try { ops.mm(l_cur, bad); } catch (...) { threw = true; }
                        if (!threw) g11_hc_ok = false;
                    };
                    q4a_mm b_small = hcm; b_small.n_lo = SN / 2;                               must_throw_hc(b_small);
                    // Non-masked width check: d_hc_res_wide has full backing for 4*(SN+16)!
                    q4a_mm b_large = hcm; b_large.n_lo = SN + 16; b_large.ldy = 4 * (SN + 16);
                    b_large.y = static_cast<float *>(d_hc_res_wide);                           must_throw_hc(b_large);
                    // Untiled gathered HC (cols != nullptr, tiles == nullptr) MUST throw!
                    q4a_mm b_gath  = hcm; b_gath.cols = static_cast<const int32_t *>(d_hc_cols); must_throw_hc(b_gath);
                    q4a_mm b_ldy   = hcm; b_ldy.ldy    = 4 * SN - 1;                           must_throw_hc(b_ldy);
                    q4a_mm b_null  = hcm; b_null.col_scale = nullptr;                          must_throw_hc(b_null);
                    q4a_mm b_alias = hcm; b_alias.col_scale = hcm.y;                           must_throw_hc(b_alias);
                    q4a_mm b_short = hcm; b_short.y = static_cast<float *>(d_hc_res_short);    must_throw_hc(b_short);
                }

                // G1.1 / N1.5: Registered BP4 head valid full-logit parity + greedy argmax route proof
                // (via ctrl_dev out_argmax[0] write) + eligible BP4 negative checks (specific error reasons)
                // + separate HC combine negative error reason!
                {
                    // Pack h_sw (plain8, rot_out=1) into BP4 [hi_plane (SN*SK/2) | lo_plane (SN*SK/2) | s_row]
                    const size_t bp4_half = ((size_t) SN * (size_t) SK) / 2u;
                    const size_t bp4_row_half = (size_t) SK / 2u;
                    const size_t bp4_k8 = (size_t) SK / 8u;
                    std::vector<uint8_t> h_bp4 = h_sw;
                    double max_lo_sq = 0.0;
                    for (int r = 0; r < SN; ++r) {
                        const uint8_t * srow = h_sw.data() + (size_t) r * (size_t) SK;
                        uint32_t * hdst = reinterpret_cast<uint32_t *>(h_bp4.data() + (size_t) r * bp4_row_half);
                        uint32_t * ldst = reinterpret_cast<uint32_t *>(h_bp4.data() + bp4_half + (size_t) r * bp4_row_half);
                        double sq = 0.0;
                        for (size_t g = 0; g < bp4_k8; ++g) {
                            const uint8_t * p8 = srow + g * 8u;
                            uint32_t hw32 = 0u, lw32 = 0u;
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t q0 = p8[j], q4 = p8[j + 4];
                                const uint32_t l0 = q0 & 15u, l4 = q4 & 15u;
                                hw32 |= (((q0 >> 4) | ((q4 >> 4) << 4)) << (8 * j));
                                lw32 |= ((l0 | (l4 << 4)) << (8 * j));
                                const double d0 = (double) l0 - 7.5, d4 = (double) l4 - 7.5;
                                sq += d0 * d0 + d4 * d4;
                            }
                            hdst[g] = hw32;
                            ldst[g] = lw32;
                        }
                        if (sq > max_lo_sq) max_lo_sq = sq;
                    }
                    const float max_lo_n2 = (float) std::sqrt(max_lo_sq) + 0.5f;
                    // Compute exact CPU reference logits for row 0..ST-1 and argmax for row 0
                    std::vector<float> ref_bp4((size_t) ST * (size_t) SN, 0.0f);
                    for (int t = 0; t < ST; ++t) {
                        for (int r = 0; r < SN; ++r) {
                            double acc = 0.0;
                            for (int c = 0; c < SK; ++c) {
                                acc += (double) h_sw_f[(size_t) r * SK + c] * (double) hsx[(size_t) t * SK + c];
                            }
                            ref_bp4[(size_t) t * SN + r] = (float) acc;
                        }
                    }
                    int32_t expect_am0 = 0;
                    for (int r = 1; r < SN; ++r) {
                        if (ref_bp4[r] > ref_bp4[expect_am0]) expect_am0 = r;
                    }

                    void * d_bp4_w    = ops.alloc(dev_idx, h_bp4.size(), q4_mem::device);
                    void * d_bp4_ctrl = ops.alloc(dev_idx, 512u, q4_mem::device);
                    void * d_bp4_y    = ops.alloc(dev_idx, (size_t) ST * (size_t) SN * sizeof(float), q4_mem::device);
                    ops.copy(l_fast, d_bp4_w, h_bp4.data(), h_bp4.size());
                    const int32_t sent_am = -999;
                    ops.fill(l_fast, d_bp4_ctrl, 0, 512u);
                    ops.copy(l_fast, d_bp4_ctrl, &sent_am, sizeof(sent_am));
                    ops.set_bp4_head(dev_idx, static_cast<const uint8_t *>(d_bp4_w), SN, max_lo_n2, d_bp4_ctrl);

                    // (1) Valid BP4 full-logit parity
                    q4a_mm bp4_ok = sm;
                    bp4_ok.w.data = static_cast<const uint8_t *>(d_bp4_w);
                    bp4_ok.y = static_cast<float *>(d_bp4_y);
                    bp4_ok.epi = q4_epi_none; bp4_ok.y2 = nullptr; bp4_ok.ldy2 = 0;
                    bp4_ok.n_lo = 0; bp4_ok.ldy = SN;
                    bool bp4_valid_ok = true;
                    try {
                        ops.mm(l_fast, bp4_ok);
                        ops.sync(l_fast);
                        std::vector<float> got_bp4((size_t) ST * (size_t) SN, 0.0f);
                        ops.copy(l_fast, got_bp4.data(), d_bp4_y, got_bp4.size() * sizeof(float));
                        ops.sync(l_fast);
                        const Metrics mbp4 = compare(got_bp4, ref_bp4, (size_t) ST * (size_t) SN);
                        if (mbp4.non_fin != 0 || mbp4.rel_l2 > 5e-2 || mbp4.max_abs > 5e-2) bp4_valid_ok = false;

                        // (2) BP4 greedy argmax route proof: ctrl_dev->out_argmax[0] is updated from -999 to expect_am0!
                        q4_launch l_bp4_am = l_fast;
                        l_bp4_am.mode.head_argmax = true;
                        q4a_mm bp4_am = bp4_ok;
                        bp4_am.T = 1;
                        ops.mm(l_bp4_am, bp4_am);
                        ops.sync(l_bp4_am);
                        int32_t got_am0 = -999;
                        ops.copy(l_bp4_am, &got_am0, d_bp4_ctrl, sizeof(got_am0));
                        ops.sync(l_bp4_am);
                        if (got_am0 != expect_am0) bp4_valid_ok = false;
                    } catch (...) {
                        bp4_valid_ok = false;
                    }

                    auto must_throw_reason = [&](const q4a_mm & bad, const char * needle) -> bool {
                        try {
                            ops.mm(l_fast, bad);
                        } catch (const std::exception & ex) {
                            return std::string(ex.what()).find(needle) != std::string::npos;
                        }
                        return false;
                    };
                    // (3) Eligible BP4 negatives (tiles==null, w.experts==null, epi != hc_combine) + specific error reasons
                    q4a_mm bp4_ldy = bp4_ok; bp4_ldy.ldy = SN - 1;
                    const bool bp4_bad_ldy_ok = must_throw_reason(bp4_ldy, "ldy");
                    q4a_mm bp4_col = bp4_ok; bp4_col.epi = q4_epi_col; bp4_col.col_scale = nullptr;
                    const bool bp4_bad_col_ok = must_throw_reason(bp4_col, "col_scale");
                    // (4) Separate HC combine negative reason check (not routed to BP4)
                    q4a_mm bp4_hc = hcm; bp4_hc.w.data = static_cast<const uint8_t *>(d_bp4_w); bp4_hc.n_lo = SN / 2;
                    const bool bp4_bad_hc_ok = must_throw_reason(bp4_hc, "n_lo");

                    ops.set_bp4_head(dev_idx, nullptr, 0, 0.0f, nullptr);
                    ops.release(dev_idx, d_bp4_w, q4_mem::device);
                    ops.release(dev_idx, d_bp4_ctrl, q4_mem::device);
                    ops.release(dev_idx, d_bp4_y, q4_mem::device);
                    if (!bp4_valid_ok || !bp4_bad_ldy_ok || !bp4_bad_col_ok || !bp4_bad_hc_ok) {
                        std::printf("    [5g bp4 diag] valid=%d ldy=%d col=%d hc=%d\n",
                                    bp4_valid_ok ? 1 : 0, bp4_bad_ldy_ok ? 1 : 0,
                                    bp4_bad_col_ok ? 1 : 0, bp4_bad_hc_ok ? 1 : 0);
                        g11_hc_ok = false;
                    }
                }
            } else {
                bool non_hip_threw = false;
                try { ops.mm(l_fast, hcm); } catch (...) { non_hip_threw = true; }
                if (!non_hip_threw) g11_hc_ok = false;
            }
            ops.release(dev_idx, d_hc_res, q4_mem::device);
            ops.release(dev_idx, d_hc_res_wide, q4_mem::device);
            ops.release(dev_idx, d_hc_inj, q4_mem::device);
            ops.release(dev_idx, d_hc_res_short, q4_mem::device);
            ops.release(dev_idx, d_hc_cols, q4_mem::device);

            // P1.11: Grouped FITQ max_experts == 0 refusal, w.experts == nullptr refusal,
            //        legal adjacent tile (e=0, slot=0) proving non-zero exact write,
            //        OOB tile e == NE with legal slot, AND valid e=0 with independently invalid slot (cols[0]=T)!
            {
                const int32_t g_cols[2]      = {0, 1};
                const int32_t g_cols_bad[2]  = {1, 0};  // cols[0] == T (1) -> OOB slot!
                const int32_t g_tiles_oob[3] = {NE, 0, 1};
                const int32_t g_tiles_ok[3]  = {0, 0, 1};
                void * d_gcols     = ops.alloc(dev_idx, sizeof(g_cols), q4_mem::device);
                void * d_gcols_bad = ops.alloc(dev_idx, sizeof(g_cols_bad), q4_mem::device);
                void * d_gtiles    = ops.alloc(dev_idx, sizeof(g_tiles_oob), q4_mem::device);
                void * d_gtiles_ok = ops.alloc(dev_idx, sizeof(g_tiles_ok), q4_mem::device);
                ops.copy(l_fast, d_gcols, g_cols, sizeof(g_cols));
                ops.copy(l_fast, d_gcols_bad, g_cols_bad, sizeof(g_cols_bad));
                ops.copy(l_fast, d_gtiles, g_tiles_oob, sizeof(g_tiles_oob));
                ops.copy(l_fast, d_gtiles_ok, g_tiles_ok, sizeof(g_tiles_ok));

                q4a_mm gm{};
                gm.w           = w_gu;
                gm.x           = static_cast<const float *>(dx);
                gm.ldx         = NIN;
                gm.y           = static_cast<float *>(dact);
                gm.ldy         = 2 * NFF;
                gm.T           = 1;
                gm.cols        = static_cast<const int32_t *>(d_gcols);
                gm.tiles       = static_cast<const int32_t *>(d_gtiles);
                gm.n_tiles     = 1;
                gm.max_experts = 0;
                bool threw_zero_me = false;
                try { ops.mm(l_fast, gm); } catch (...) { threw_zero_me = true; }
                if (!threw_zero_me) p111_fitq_ok = false;

                // Grouped FITQ without experts pointer table (only w.data set) OR misaligned w.experts MUST throw!
                q4a_mm gm_no_tbl = gm;
                gm_no_tbl.max_experts = NE;
                gm_no_tbl.tiles = static_cast<const int32_t *>(d_gtiles_ok);
                gm_no_tbl.w.experts = nullptr;
                gm_no_tbl.w.data    = static_cast<const uint8_t *>(d_gu_slice);
                bool threw_no_tbl = false, threw_mis_tbl = false;
                try { ops.mm(l_fast, gm_no_tbl); } catch (...) { threw_no_tbl = true; }
                q4a_mm gm_mis_tbl = gm;
                gm_mis_tbl.max_experts = NE;
                gm_mis_tbl.tiles = static_cast<const int32_t *>(d_gtiles_ok);
                gm_mis_tbl.w.experts = reinterpret_cast<const uint8_t * const *>(
                    reinterpret_cast<const uint8_t *>(d_gu_ptrs) + 1u);
                try { ops.mm(l_fast, gm_mis_tbl); } catch (...) { threw_mis_tbl = true; }
                if (!threw_no_tbl || !threw_mis_tbl) p111_fitq_ok = false;

                // P1.11 / F6.1.5 / F6.1.6 / N1.5:
                // (1) Matching successful HIP moe_pf_up (T=16, K=128, N=128, n_ff=64, rot_out=128, distinct rows)
                //     comparing PACKED (lda=128) vs PADDED (lda=144 with sentinel padding in [128..143]) across
                //     consecutive GEMM + HIP SwiGLU and CPU reference!
                // (2) Specific error-reason negative checks on moe_pf_up, moe_pf_up_bf16, AND moe_pf_down_bf16
                //     (null/misaligned experts, T * k_il overflow, 2 * n_ff mismatch, and F6.1.6 large-width / grid limit)!
                {
                    if (is_hip) {
                        const int PF_T = 16, PF_K = 128, PF_NFF = 64, PF_N = 2 * PF_NFF;
                        const int PF_LDA_PACK = PF_N, PF_LDA_PAD = PF_N + 16;
                        const size_t pf_strm = (size_t) PF_N * (size_t) PF_K;
                        const size_t pf_srow = (size_t) PF_N * sizeof(uint16_t);
                        const size_t pf_tot  = ((pf_strm + pf_srow + 63u) & ~63u);
                        std::vector<uint8_t> h_pfw(pf_tot, 128u);
                        const uint16_t pf_s16 = f32_to_f16(0.015625f);
                        for (int r = 0; r < PF_N; ++r) {
                            std::memcpy(h_pfw.data() + pf_strm + (size_t) r * 2u, &pf_s16, 2u);
                            for (int c = 0; c < PF_K; ++c) {
                                h_pfw[(size_t) r * PF_K + c] = (uint8_t) (128 + ((r * 37 + c * 19) % 97) - 48);
                            }
                        }
                        q4_fitq_slice_desc pfsd{};
                        pfsd.off_streams = 0; pfsd.off_s_row = pf_strm; pfsd.off_out_signs = UINT64_MAX;
                        pfsd.unit = 1.0f; pfsd.centre256 = 32768; pfsd.rot_in = 1; pfsd.rot_out = 128;
                        pfsd.raw_n_out = PF_N; pfsd.code = -1; pfsd.repacked = 0; pfsd.shared_in = 1;

                        // Distinct rows so wrong stride (2*n_ff instead of lda) immediately corrupts rows 1..15!
                        std::vector<float> h_pfx((size_t) PF_T * PF_K, 0.0f);
                        for (int t = 0; t < PF_T; ++t) {
                            for (int c = 0; c < PF_K; ++c) {
                                h_pfx[(size_t) t * PF_K + c] =
                                    (0.15f + 0.04f * (float) t) * std::cos((float) (t * 13 + c + 1));
                            }
                        }
                        std::vector<int32_t> h_pfb(PF_T);
                        for (int t = 0; t < PF_T; ++t) h_pfb[t] = t;
                        const int32_t h_pft[3] = {0, 0, PF_T};

                        void * d_pfw    = ops.alloc(dev_idx, pf_tot, q4_mem::device);
                        void * d_pfsd   = ops.alloc(dev_idx, sizeof(pfsd), q4_mem::device);
                        void * d_pfx    = ops.alloc(dev_idx, h_pfx.size() * sizeof(float), q4_mem::device);
                        void * d_pfb    = ops.alloc(dev_idx, h_pfb.size() * sizeof(int32_t), q4_mem::device);
                        void * d_pft    = ops.alloc(dev_idx, sizeof(h_pft), q4_mem::device);
                        const uint8_t * h_pfptrs[1] = {static_cast<const uint8_t *>(d_pfw)};
                        void * d_pfptrs = ops.alloc(dev_idx, sizeof(h_pfptrs), q4_mem::device);
                        void * d_pf_pack = ops.alloc(dev_idx, (size_t) PF_T * PF_LDA_PACK * sizeof(float), q4_mem::device);
                        const float pf_pad_sent = -777.25f;
                        std::vector<float> h_pad_init((size_t) PF_T * PF_LDA_PAD, pf_pad_sent);
                        void * d_pf_pad = ops.alloc(dev_idx, h_pad_init.size() * sizeof(float), q4_mem::device);

                        ops.copy(l_fast, d_pfw, h_pfw.data(), pf_tot);
                        ops.copy(l_fast, d_pfsd, &pfsd, sizeof(pfsd));
                        ops.copy(l_fast, d_pfx, h_pfx.data(), h_pfx.size() * sizeof(float));
                        ops.copy(l_fast, d_pfb, h_pfb.data(), h_pfb.size() * sizeof(int32_t));
                        ops.copy(l_fast, d_pft, h_pft, sizeof(h_pft));
                        ops.copy(l_fast, d_pfptrs, h_pfptrs, sizeof(h_pfptrs));
                        ops.fill(l_fast, d_pf_pack, 0, (size_t) PF_T * PF_LDA_PACK * sizeof(float));
                        ops.copy(l_fast, d_pf_pad, h_pad_init.data(), h_pad_init.size() * sizeof(float));

                        q4a_moe pf_ok{};
                        pf_ok.gate_up.data = static_cast<const uint8_t *>(d_pfw);
                        pf_ok.gate_up.experts = static_cast<const uint8_t * const *>(d_pfptrs);
                        pf_ok.gate_up.type = q4::T_FITQ; pf_ok.gate_up.n_in = PF_K; pf_ok.gate_up.n_out = PF_N;
                        pf_ok.gate_up.fitq = static_cast<const q4_fitq_slice_desc *>(d_pfsd);
                        pf_ok.gate_up.fitq_rot_in = 1; pf_ok.gate_up.fitq_rot_out = 128;
                        pf_ok.gate_up.fitq_shared_in = 1; pf_ok.gate_up.fitq_code_mask = 1; pf_ok.gate_up.fitq_dom_code = -1;
                        pf_ok.cur = static_cast<const float *>(d_pfx); pf_ok.ldx = PF_K;
                        pf_ok.act = static_cast<float *>(d_pf_pack); pf_ok.lda = PF_LDA_PACK;
                        pf_ok.T = PF_T; pf_ok.k0 = 1; pf_ok.k_il = 1;
                        pf_ok.n_expert = 1; pf_ok.n_ff = PF_NFF; pf_ok.n_embd = PF_K;
                        pf_ok.bucket = static_cast<int32_t *>(d_pfb);
                        pf_ok.tiles  = static_cast<int32_t *>(d_pft);
                        pf_ok.n_tiles = 1;

                        const bool ok_pack = ops.moe_pf_up(l_fast, pf_ok);
                        q4a_moe pf_pad = pf_ok;
                        pf_pad.act = static_cast<float *>(d_pf_pad);
                        pf_pad.lda = PF_LDA_PAD;
                        const bool ok_pad = ops.moe_pf_up(l_fast, pf_pad);
                        ops.sync(l_fast);

                        std::vector<float> got_pack((size_t) PF_T * PF_LDA_PACK, 0.0f);
                        std::vector<float> got_pad((size_t) PF_T * PF_LDA_PAD, 0.0f);
                        ops.copy(l_fast, got_pack.data(), d_pf_pack, got_pack.size() * sizeof(float));
                        ops.copy(l_fast, got_pad.data(), d_pf_pad, got_pad.size() * sizeof(float));
                        ops.sync(l_fast);

                        std::vector<float> pack_sw((size_t) PF_T * PF_NFF), pad_sw((size_t) PF_T * PF_NFF);
                        bool sent_intact = true;
                        for (int t = 0; t < PF_T; ++t) {
                            for (int c = 0; c < PF_NFF; ++c) {
                                pack_sw[(size_t) t * PF_NFF + c] = got_pack[(size_t) t * PF_LDA_PACK + c];
                                pad_sw[(size_t) t * PF_NFF + c]  = got_pad[(size_t) t * PF_LDA_PAD + c];
                            }
                            for (int c = PF_N; c < PF_LDA_PAD; ++c) {
                                if (got_pad[(size_t) t * PF_LDA_PAD + c] != pf_pad_sent) sent_intact = false;
                            }
                        }
                        const Metrics m_pad = compare(pad_sw, pack_sw, (size_t) PF_T * PF_NFF);
                        // Independent CPU numerical reference for plain8 FITQ (rot_in=1, rot_out=128) + SwiGLU!
                        auto ref_plain8_rot128 = [](const std::vector<float> & x_in, int T_rows, int K_in,
                                                    const std::vector<uint8_t> & w_u8, float s_val, int N_out) {
                            std::vector<float> y_out((size_t) T_rows * (size_t) N_out, 0.0f);
                            const float inv_s128 = 1.0f / std::sqrt(128.0f);
                            for (int t = 0; t < T_rows; ++t) {
                                std::vector<float> raw((size_t) N_out, 0.0f);
                                for (int r = 0; r < N_out; ++r) {
                                    double acc = 0.0;
                                    for (int c = 0; c < K_in; ++c) {
                                        const double wv = (static_cast<double>(w_u8[(size_t) r * (size_t) K_in + (size_t) c]) - 128.0) *
                                                          static_cast<double>(s_val);
                                        acc += wv * static_cast<double>(x_in[(size_t) t * (size_t) K_in + (size_t) c]);
                                    }
                                    raw[(size_t) r] = static_cast<float>(acc);
                                }
                                for (int base = 0; base < N_out; base += 128) {
                                    for (int h = 1; h < 128; h <<= 1) {
                                        for (int i = 0; i < 128; i += (h << 1)) {
                                            for (int j = 0; j < h; ++j) {
                                                const float u = raw[(size_t) (base + i + j)];
                                                const float v = raw[(size_t) (base + i + j + h)];
                                                raw[(size_t) (base + i + j)]     = u + v;
                                                raw[(size_t) (base + i + j + h)] = u - v;
                                            }
                                        }
                                    }
                                    for (int i = 0; i < 128; ++i) {
                                        y_out[(size_t) t * (size_t) N_out + (size_t) (base + i)] =
                                            raw[(size_t) (base + i)] * inv_s128;
                                    }
                                }
                            }
                            return y_out;
                        };
                        const std::vector<float> ref_pf_gu =
                            ref_plain8_rot128(h_pfx, PF_T, PF_K, h_pfw, 0.015625f, PF_N);
                        std::vector<float> ref_pf_sw((size_t) PF_T * PF_NFF, 0.0f);
                        for (int t = 0; t < PF_T; ++t) {
                            for (int c = 0; c < PF_NFF; ++c) {
                                const float g = ref_pf_gu[(size_t) t * PF_N + c];
                                const float u = ref_pf_gu[(size_t) t * PF_N + PF_NFF + c];
                                const float silu_g = g / (1.0f + std::exp(-g));
                                ref_pf_sw[(size_t) t * PF_NFF + c] = silu_g * u;
                            }
                        }
                        const Metrics m_ref_pack = compare(pack_sw, ref_pf_sw, (size_t) PF_T * PF_NFF);
                        const Metrics m_ref_pad  = compare(pad_sw, ref_pf_sw, (size_t) PF_T * PF_NFF);
                        double energy = 0.0;
                        for (float v : pack_sw) energy += (double) v * (double) v;
                        if (!ok_pack || !ok_pad || !sent_intact || m_pad.non_fin != 0 ||
                            m_pad.max_abs > 1e-4 || energy <= 1e-4 ||
                            m_ref_pack.non_fin != 0 || m_ref_pack.rel_l2 > 0.05 ||
                            m_ref_pad.non_fin != 0 || m_ref_pad.rel_l2 > 0.05) {
                            std::printf("    [5g F6.1.5 diag] pack=%d pad=%d sent=%d max=%.3e E=%.3e ref_p=%.3e ref_d=%.3e\n",
                                        ok_pack ? 1 : 0, ok_pad ? 1 : 0, sent_intact ? 1 : 0, m_pad.max_abs, energy,
                                        m_ref_pack.rel_l2, m_ref_pad.rel_l2);
                            p111_fitq_ok = false;
                        }

                        // N1.5: Positive successful HIP controls for BOTH moe_pf_up_bf16 AND moe_pf_down_bf16
                        //       verified end-to-end against independent CPU numerical reference!
                        {
                            const size_t dn_strm = (size_t) PF_K * (size_t) PF_NFF;
                            const size_t dn_srow = (size_t) PF_K * sizeof(uint16_t);
                            const size_t dn_tot  = ((dn_strm + dn_srow + 63u) & ~63u);
                            std::vector<uint8_t> h_dnw(dn_tot, 128u);
                            const uint16_t dn_s16 = f32_to_f16(0.015625f);
                            for (int r = 0; r < PF_K; ++r) {
                                std::memcpy(h_dnw.data() + dn_strm + (size_t) r * 2u, &dn_s16, 2u);
                                for (int c = 0; c < PF_NFF; ++c) {
                                    h_dnw[(size_t) r * PF_NFF + c] = (uint8_t) (128 + ((r * 41 + c * 23) % 97) - 48);
                                }
                            }
                            q4_fitq_slice_desc dnsd{};
                            dnsd.off_streams = 0; dnsd.off_s_row = dn_strm; dnsd.off_out_signs = UINT64_MAX;
                            dnsd.unit = 1.0f; dnsd.centre256 = 32768; dnsd.rot_in = 1; dnsd.rot_out = 128;
                            dnsd.raw_n_out = PF_K; dnsd.code = -1; dnsd.repacked = 0; dnsd.shared_in = 1;

                            std::vector<float> h_dn_wts((size_t) PF_T, 0.75f);
                            std::vector<float> h_dn_bias((size_t) PF_T * PF_K, 0.0f);
                            for (size_t i = 0; i < h_dn_bias.size(); ++i) {
                                h_dn_bias[i] = 0.02f * std::sin((float) (i + 1u));
                            }
                            q4_step h_step{};
                            h_step.T = PF_T;

                            void * d_dnw      = ops.alloc(dev_idx, dn_tot, q4_mem::device);
                            void * d_dnsd     = ops.alloc(dev_idx, sizeof(dnsd), q4_mem::device);
                            const uint8_t * h_dnptrs[1] = {static_cast<const uint8_t *>(d_dnw)};
                            void * d_dnptrs   = ops.alloc(dev_idx, sizeof(h_dnptrs), q4_mem::device);
                            void * d_bf_act   = ops.alloc(dev_idx, (size_t) PF_T * PF_N * sizeof(float), q4_mem::device);
                            void * d_bf_lane  = ops.alloc(dev_idx, (size_t) PF_T * PF_K * sizeof(float), q4_mem::device);
                            void * d_bf_bias  = ops.alloc(dev_idx, h_dn_bias.size() * sizeof(float), q4_mem::device);
                            void * d_bf_wts   = ops.alloc(dev_idx, h_dn_wts.size() * sizeof(float), q4_mem::device);
                            void * d_bf_out   = ops.alloc(dev_idx, (size_t) PF_T * PF_K * sizeof(float), q4_mem::device);
                            void * d_bf_step  = ops.alloc(dev_idx, sizeof(h_step), q4_mem::device);

                            ops.copy(l_fast, d_dnw, h_dnw.data(), dn_tot);
                            ops.copy(l_fast, d_dnsd, &dnsd, sizeof(dnsd));
                            ops.copy(l_fast, d_dnptrs, h_dnptrs, sizeof(h_dnptrs));
                            ops.fill(l_fast, d_bf_act, 0, (size_t) PF_T * PF_N * sizeof(float));
                            ops.fill(l_fast, d_bf_lane, 0, (size_t) PF_T * PF_K * sizeof(float));
                            ops.copy(l_fast, d_bf_bias, h_dn_bias.data(), h_dn_bias.size() * sizeof(float));
                            ops.copy(l_fast, d_bf_wts, h_dn_wts.data(), h_dn_wts.size() * sizeof(float));
                            ops.fill(l_fast, d_bf_out, 0, (size_t) PF_T * PF_K * sizeof(float));
                            ops.copy(l_fast, d_bf_step, &h_step, sizeof(h_step));

                            q4a_moe pf_bf = pf_ok;
                            pf_bf.act             = static_cast<float *>(d_bf_act);
                            pf_bf.lda             = PF_N;
                            pf_bf.lane            = static_cast<float *>(d_bf_lane);
                            pf_bf.ldlane          = PF_K;
                            pf_bf.down.data       = static_cast<const uint8_t *>(d_dnw);
                            pf_bf.down.experts    = static_cast<const uint8_t * const *>(d_dnptrs);
                            pf_bf.down.type       = q4::T_FITQ;
                            pf_bf.down.n_in       = PF_NFF;
                            pf_bf.down.n_out      = PF_K;
                            pf_bf.down.fitq       = static_cast<const q4_fitq_slice_desc *>(d_dnsd);
                            pf_bf.down.fitq_rot_in    = 1;
                            pf_bf.down.fitq_rot_out   = 128;
                            pf_bf.down.fitq_shared_in = 1;
                            pf_bf.down.fitq_code_mask = 1;
                            pf_bf.down.fitq_dom_code  = -1;

                            q4a_fb comb{};
                            comb.seq.step  = static_cast<const q4_step *>(d_bf_step);
                            comb.seq.T_cap = PF_T;
                            comb.n         = PF_K;
                            comb.a         = static_cast<const float *>(d_bf_lane);
                            comb.b         = static_cast<const float *>(d_bf_bias);
                            comb.y         = static_cast<float *>(d_bf_out);
                            comb.k0        = 1;
                            comb.k_il      = 1;
                            comb.wts       = static_cast<const float *>(d_bf_wts);
                            comb.lwt       = 1;

                            const bool ok_up_bf   = ops.moe_pf_up_bf16(l_fast, pf_bf);
                            const bool ok_down_bf = ok_up_bf && ops.moe_pf_down_bf16(l_fast, pf_bf, true, comb);
                            ops.sync(l_fast);

                            std::vector<float> got_bf((size_t) PF_T * PF_K, 0.0f);
                            ops.copy(l_fast, got_bf.data(), d_bf_out, got_bf.size() * sizeof(float));
                            ops.sync(l_fast);

                            const std::vector<float> ref_dn =
                                ref_plain8_rot128(ref_pf_sw, PF_T, PF_NFF, h_dnw, 0.015625f, PF_K);
                            std::vector<float> ref_bf((size_t) PF_T * PF_K, 0.0f);
                            for (int t = 0; t < PF_T; ++t) {
                                for (int c = 0; c < PF_K; ++c) {
                                    const size_t idx = (size_t) t * PF_K + (size_t) c;
                                    ref_bf[idx] = ref_dn[idx] * h_dn_wts[(size_t) t] + h_dn_bias[idx];
                                }
                            }
                            const Metrics m_bf = compare(got_bf, ref_bf, ref_bf.size());
                            if (!ok_up_bf || !ok_down_bf || m_bf.non_fin != 0 || m_bf.rel_l2 > 0.08) {
                                std::printf("    [5g N1.5 bf16 diag] up=%d down=%d non_fin=%d rel=%.3e max=%.3e\n",
                                            ok_up_bf ? 1 : 0, ok_down_bf ? 1 : 0, m_bf.non_fin, m_bf.rel_l2, m_bf.max_abs);
                                p111_fitq_ok = false;
                            }

                            ops.release(dev_idx, d_dnw, q4_mem::device);
                            ops.release(dev_idx, d_dnsd, q4_mem::device);
                            ops.release(dev_idx, d_dnptrs, q4_mem::device);
                            ops.release(dev_idx, d_bf_act, q4_mem::device);
                            ops.release(dev_idx, d_bf_lane, q4_mem::device);
                            ops.release(dev_idx, d_bf_bias, q4_mem::device);
                            ops.release(dev_idx, d_bf_wts, q4_mem::device);
                            ops.release(dev_idx, d_bf_out, q4_mem::device);
                            ops.release(dev_idx, d_bf_step, q4_mem::device);
                        }

                        // F6.1.6 / N1.5: Reach q4g_fitq_moe_pf_up directly with N = 2,147,483,632 (lda == n_out!),
                        // verify oversized dense grid-product rejection BEFORE launching any rotation/GEMM kernel,
                        // and verify n_ff mismatch & HIP n_tiles > 65535 throws!
                        auto must_throw_up_msg = [&](const char * ptag, const q4a_moe & bad, const char * needle) {
                            bool ok = false;
                            try {
                                (void) ops.moe_pf_up(l_fast, bad);
                            } catch (const std::exception & ex) {
                                ok = (std::string(ex.what()).find(needle) != std::string::npos);
                            }
                            if (!ok) {
                                std::printf("    [5g F6.1.6 diag] %s missing '%s'\n", ptag, needle);
                                p111_fitq_ok = false;
                            }
                        };
                        // pf_big_n passes q4g_backend.cu:3327-3329 (lda == n_out, 2*n_ff == n_out) and reaches
                        // q4g_fitq_moe_pf_up's widened 64-bit checks (returns false cleanly for rot_out=1 without launch).
                        q4a_moe pf_big_n = pf_ok;
                        pf_big_n.gate_up.fitq_rot_out = 1;
                        pf_big_n.gate_up.n_out        = 2147483632;
                        pf_big_n.n_ff                 = 1073741816;
                        pf_big_n.lda                  = pf_big_n.gate_up.n_out;
                        bool big_n_reached_clean = false;
                        try {
                            big_n_reached_clean = !ops.moe_pf_up(l_fast, pf_big_n);
                        } catch (...) {
                            big_n_reached_clean = false;
                        }
                        if (!big_n_reached_clean) {
                            std::printf("    [5g F6.1.6 diag] big_n failed to reach q4g_fitq_moe_pf_up cleanly\n");
                            p111_fitq_ok = false;
                        }
                        // Also reach q4g_fitq_moe_pf_up with rot_out=128, huge aligned N=2,147,483,520, n_tiles=65536!
                        q4a_moe pf_big_n_tiles = pf_ok;
                        pf_big_n_tiles.gate_up.fitq_rot_out = 128;
                        pf_big_n_tiles.gate_up.n_out        = 2147483520;
                        pf_big_n_tiles.n_ff                 = 1073741760;
                        pf_big_n_tiles.lda                  = pf_big_n_tiles.gate_up.n_out;
                        pf_big_n_tiles.n_tiles              = 65536;
                        must_throw_up_msg("big_n_tiles", pf_big_n_tiles, "65535");

                        q4a_moe pf_bad_nff = pf_ok;
                        pf_bad_nff.n_ff = PF_NFF + 1;
                        must_throw_up_msg("bad_2nff", pf_bad_nff, "2 * n_ff");
                        q4a_moe pf_big_tiles = pf_ok;
                        pf_big_tiles.n_tiles = 65536;
                        must_throw_up_msg("big_tiles", pf_big_tiles, "65535");

                        // F6.1.6: Oversized dense grid product (N=2,147,483,520, T=8192 -> n_m*n_n > INT32_MAX) MUST
                        // throw BEFORE launching any rotation/GEMM kernel (safe even with small backing buffers)!
                        q4a_mm mm_big_grid{};
                        mm_big_grid.w.type         = q4::T_FITQ;
                        mm_big_grid.w.n_in         = PF_K;
                        mm_big_grid.w.n_out        = 2147483520;
                        mm_big_grid.w.data         = static_cast<const uint8_t *>(d_pfw);
                        mm_big_grid.w.fitq         = static_cast<const q4_fitq_slice_desc *>(d_pfsd);
                        mm_big_grid.w.fitq_rot_in  = 1;
                        mm_big_grid.w.fitq_rot_out = 128;
                        mm_big_grid.x              = static_cast<const float *>(d_pfx);
                        mm_big_grid.ldx            = PF_K;
                        mm_big_grid.y              = static_cast<float *>(d_pf_pack);
                        mm_big_grid.ldy            = mm_big_grid.w.n_out;
                        mm_big_grid.T              = 8192;
                        mm_big_grid.epi            = q4_epi_none;
                        bool mm_grid_threw = false;
                        try {
                            ops.mm(l_fast, mm_big_grid);
                        } catch (const std::exception & ex) {
                            const std::string msg = ex.what();
                            mm_grid_threw = (msg.find("INT32_MAX") != std::string::npos ||
                                             msg.find("scratch") != std::string::npos ||
                                             msg.find("overflow") != std::string::npos);
                        }
                        if (!mm_grid_threw) {
                            std::printf("    [5g F6.1.6 diag] mm_big_grid did not reject oversized grid\n");
                            p111_fitq_ok = false;
                        }

                        ops.release(dev_idx, d_pfw, q4_mem::device);
                        ops.release(dev_idx, d_pfsd, q4_mem::device);
                        ops.release(dev_idx, d_pfx, q4_mem::device);
                        ops.release(dev_idx, d_pfb, q4_mem::device);
                        ops.release(dev_idx, d_pft, q4_mem::device);
                        ops.release(dev_idx, d_pfptrs, q4_mem::device);
                        ops.release(dev_idx, d_pf_pack, q4_mem::device);
                        ops.release(dev_idx, d_pf_pad, q4_mem::device);
                    }

                    q4a_moe pf_a{};
                    pf_a.gate_up = w_gu;
                    pf_a.gate_up.data = static_cast<const uint8_t *>(d_gu_slice);
                    pf_a.gate_up.fitq_shared_in = 1;
                    pf_a.down = w_dn;
                    pf_a.cur = static_cast<const float *>(dx); pf_a.ldx = NIN;
                    pf_a.act = static_cast<float *>(dact); pf_a.lda = 2 * NFF;
                    pf_a.T = 16; pf_a.k0 = 2; pf_a.k_il = 2; pf_a.n_expert = NE; pf_a.n_ff = NFF; pf_a.n_embd = NIN;
                    pf_a.bucket = static_cast<int32_t *>(d_gcols);
                    pf_a.tiles = static_cast<int32_t *>(d_gtiles_ok);
                    pf_a.n_tiles = 1;
                    auto must_throw_pf = [&](const char * ptag, const q4a_moe & bad_pf, const char * needle) {
                        bool t1 = false, t2 = false;
                        try {
                            (void) ops.moe_pf_up(l_fast, bad_pf);
                        } catch (const std::exception & ex) {
                            t1 = (std::string(ex.what()).find(needle) != std::string::npos);
                        }
                        try {
                            (void) ops.moe_pf_up_bf16(l_fast, bad_pf);
                        } catch (const std::exception & ex) {
                            t2 = (std::string(ex.what()).find(needle) != std::string::npos);
                        }
                        if (!t1 || !t2) {
                            std::printf("    [5g pf diag] %s (%s) t1=%d t2=%d\n", ptag, needle, t1 ? 1 : 0, t2 ? 1 : 0);
                            p111_fitq_ok = false;
                        }
                    };
                    q4a_moe pf_null = pf_a; pf_null.gate_up.experts = nullptr;
                    must_throw_pf("null_exp", pf_null, "experts");
                    q4a_moe pf_mis = pf_a;
                    pf_mis.gate_up.experts = reinterpret_cast<const uint8_t * const *>(
                        reinterpret_cast<const uint8_t *>(d_gu_ptrs) + 1u);
                    must_throw_pf("mis_exp", pf_mis, "aligned");
                    q4a_moe pf_ovf = pf_a; pf_ovf.T = (INT32_MAX / 2) + 2; pf_ovf.k0 = 2; pf_ovf.k_il = 2;
                    must_throw_pf("ovf_tk", pf_ovf, "INT32_MAX");

                    // N1.5: Also check moe_pf_down_bf16 negatives with specific error reasons!
                    auto must_throw_down = [&](const char * ptag, const q4a_moe & bad_dn, const char * needle) {
                        bool td = false;
                        q4a_fb dummy_fb{};
                        try {
                            (void) ops.moe_pf_down_bf16(l_fast, bad_dn, true, dummy_fb);
                        } catch (const std::exception & ex) {
                            td = (std::string(ex.what()).find(needle) != std::string::npos);
                        }
                        if (!td) {
                            std::printf("    [5g pf down diag] %s missing '%s'\n", ptag, needle);
                            p111_fitq_ok = false;
                        }
                    };
                    q4a_moe dn_null = pf_a; dn_null.down.experts = nullptr;
                    must_throw_down("dn_null_exp", dn_null, "experts");
                    q4a_moe dn_mis = pf_a;
                    dn_mis.down.experts = reinterpret_cast<const uint8_t * const *>(
                        reinterpret_cast<const uint8_t *>(d_dn_ptrs) + 1u);
                    must_throw_down("dn_mis_exp", dn_mis, "aligned");
                    q4a_moe dn_ovf = pf_a; dn_ovf.T = (INT32_MAX / 2) + 2; dn_ovf.k_il = 2;
                    must_throw_down("dn_ovf_tk", dn_ovf, "overflow");
                }

                // N1.5: Canary-guard rows AFTER logical output (T + 2 = 3 rows) on grouped FITQ!
                gm.max_experts = NE;
                const size_t row_el = (size_t) 2 * NFF;
                const size_t can_el = 3u * row_el;  // row 0 = logical output; rows 1,2 = post-T canaries!
                void * d_gact_can = ops.alloc(dev_idx, can_el * sizeof(float), q4_mem::device);
                gm.y = static_cast<float *>(d_gact_can);
                std::vector<float> gsent(can_el, -444.0f);
                // Independent CPU reference for expert 0 on token 0!
                std::vector<float> ref_e0(row_el, 0.0f);
                for (int r = 0; r < 2 * NFF; ++r) {
                    double acc = 0.0;
                    for (int c = 0; c < NIN; ++c) acc += (double) w_gu_f32[(size_t) r * NIN + c] * (double) hx[c];
                    ref_e0[r] = (float) acc;
                }
                for (const q4_launch & l_cur : {l_fast, l_rep}) {
                    // (1) OOB expert e == NE with legal slot leaves ALL 3 rows (logical + canaries) untouched:
                    gm.tiles = static_cast<const int32_t *>(d_gtiles);
                    gm.cols  = static_cast<const int32_t *>(d_gcols);
                    ops.copy(l_cur, d_gact_can, gsent.data(), gsent.size() * sizeof(float));
                    ops.mm(l_cur, gm);
                    ops.sync(l_cur);
                    std::vector<float> ggot(can_el, 0.0f);
                    ops.copy(l_cur, ggot.data(), d_gact_can, ggot.size() * sizeof(float));
                    ops.sync(l_cur);
                    if (ggot != gsent) p111_fitq_ok = false;

                    // (2) Legal adjacent tile e == 0, valid slot 0 writes exact non-zero row 0 AND leaves canaries 1..2 untouched!
                    gm.tiles = static_cast<const int32_t *>(d_gtiles_ok);
                    gm.cols  = static_cast<const int32_t *>(d_gcols);
                    ops.copy(l_cur, d_gact_can, gsent.data(), gsent.size() * sizeof(float));
                    ops.mm(l_cur, gm);
                    ops.sync(l_cur);
                    ops.copy(l_cur, ggot.data(), d_gact_can, ggot.size() * sizeof(float));
                    ops.sync(l_cur);
                    const std::vector<float> ggot_row0(ggot.begin(), ggot.begin() + row_el);
                    const Metrics mg0 = compare(ggot_row0, ref_e0, row_el);
                    if (mg0.non_fin != 0 || mg0.rel_l2 > 5e-2 || ggot_row0 == std::vector<float>(row_el, -444.0f)) p111_fitq_ok = false;
                    for (size_t i = row_el; i < can_el; ++i) if (ggot[i] != -444.0f) p111_fitq_ok = false;

                    // (3) Valid resident expert e == 0 with independently invalid slot cols[0] == T (1) leaves ALL 3 rows untouched!
                    gm.tiles = static_cast<const int32_t *>(d_gtiles_ok);
                    gm.cols  = static_cast<const int32_t *>(d_gcols_bad);
                    ops.copy(l_cur, d_gact_can, gsent.data(), gsent.size() * sizeof(float));
                    ops.mm(l_cur, gm);
                    ops.sync(l_cur);
                    ops.copy(l_cur, ggot.data(), d_gact_can, ggot.size() * sizeof(float));
                    ops.sync(l_cur);
                    if (ggot != gsent) p111_fitq_ok = false;
                }
                ops.release(dev_idx, d_gact_can, q4_mem::device);
                ops.release(dev_idx, d_gcols, q4_mem::device);
                ops.release(dev_idx, d_gcols_bad, q4_mem::device);
                ops.release(dev_idx, d_gtiles, q4_mem::device);
                ops.release(dev_idx, d_gtiles_ok, q4_mem::device);
            }
            ops.release(dev_idx, d_sw, q4_mem::device);
            ops.release(dev_idx, d_ssd, q4_mem::device);
            ops.release(dev_idx, d_sx, q4_mem::device);
            ops.release(dev_idx, d_sy1, q4_mem::device);
            ops.release(dev_idx, d_sy2, q4_mem::device);
        }

        if (!(g12_ok && gen_grew && sync_fail_quarantine_ok && expert_ok && misalign_threw &&
              dense_null_threw && split_epi_ok && g11_hc_ok && p111_fitq_ok)) {
            std::printf("    [5g diag] g12=%d gen=%d syncQ=%d exp=%d mis=%d dnull=%d split=%d g11=%d p111=%d\n",
                        g12_ok ? 1 : 0, gen_grew ? 1 : 0, sync_fail_quarantine_ok ? 1 : 0, expert_ok ? 1 : 0,
                        misalign_threw ? 1 : 0, dense_null_threw ? 1 : 0, split_epi_ok ? 1 : 0,
                        g11_hc_ok ? 1 : 0, p111_fitq_ok ? 1 : 0);
        }
        check(g12_ok && gen_grew && sync_fail_quarantine_ok && expert_ok && misalign_threw &&
                  dense_null_threw && split_epi_ok && g11_hc_ok && p111_fitq_ok,
              "N0.1/F1.1/G1.1/G1.2/P1.5/P1.11 FITQ repacked, guarded split/V100, HC combine, neg-dev/overflow, sync-fail quarantine & grouped OOB");

        ops.release(dev_idx, d_gu_slice, q4_mem::device);
        ops.release(dev_idx, d_dn_slice, q4_mem::device);
        ops.release(dev_idx, d_gu_ptrs, q4_mem::device);
        ops.release(dev_idx, d_dn_ptrs, q4_mem::device);
        ops.release(dev_idx, d_sd_gu, q4_mem::device);
        ops.release(dev_idx, d_sd_dn, q4_mem::device);
        ops.release(dev_idx, dx, q4_mem::device);
        ops.release(dev_idx, dsel, q4_mem::device);
        ops.release(dev_idx, dwts, q4_mem::device);
        ops.release(dev_idx, dsh, q4_mem::device);
        ops.release(dev_idx, dact, q4_mem::device);
        ops.release(dev_idx, dlane, q4_mem::device);
        ops.release(dev_idx, dout, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 5h. P1.11 + N1.5: NVFP4 tile/epilogue/bounds across T=1,15,16,17,31,32,33,63,64,65
    //     + all 16 FP4 nibbles (incl. -0.0) + non-unit scales + duplicate/absent experts + sentinel bounds.
    // -------------------------------------------------------------------------
    {
        Rng rng(0x508899aaull + (uint64_t) dev_idx);
        const int NIN = 128, NOUT = 128, NE = 4, K = 2, TMAX = 65;
        const size_t rb = q4::row_bytes(q4::T_NVFP4, NIN);  // (128/64)*36 = 72 bytes
        std::vector<uint8_t> hw((size_t) NE * NOUT * rb, 0u);
        // Pack all 16 FP4 nibbles (0..15 incl. 0x8 = -0.0) with non-unit UE4M3 scales!
        const uint8_t scales[4] = {0x38u, 0x42u, 0x4cu, 0x54u};  // non-unit valid UE4M3 scales
        for (int e = 0; e < NE; ++e) {
            for (int r = 0; r < NOUT; ++r) {
                uint8_t * row = hw.data() + ((size_t) e * NOUT + r) * rb;
                for (int b = 0; b < NIN / 64; ++b) {
                    uint8_t * blk = row + (size_t) b * 36u;
                    for (int s = 0; s < 4; ++s) {
                        blk[s] = scales[(e + r + b + s) & 3];
                        uint8_t * qs = blk + 4 + 8 * s;
                        for (int j = 0; j < 8; ++j) {
                            const uint8_t lo = (uint8_t) ((r + b + j) & 15);
                            const uint8_t hi = (uint8_t) ((r + b + j + 8) & 15);  // hits 0x8 (-0.0) every block
                            qs[j] = (uint8_t) (lo | (hi << 4));
                        }
                    }
                }
            }
        }
        std::vector<float> hx((size_t) TMAX * NIN);
        for (auto & v : hx) v = rng.uniform(-1.0f, 1.0f);

        void * dw_all = ops.alloc(dev_idx, hw.size(), q4_mem::device);
        ops.copy(l_fast, dw_all, hw.data(), hw.size());
        // Expert 0,1,2 resident; expert 3 absent (nullptr)!
        const uint8_t * base_w = static_cast<const uint8_t *>(dw_all);
        const uint8_t * h_eptrs[NE] = {base_w, base_w + (size_t) NOUT * rb, base_w + 2u * (size_t) NOUT * rb, nullptr};
        void * d_eptrs = ops.alloc(dev_idx, sizeof(h_eptrs), q4_mem::device);
        ops.copy(l_fast, d_eptrs, h_eptrs, sizeof(h_eptrs));

        void * dx  = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
        void * dyf = ops.alloc(dev_idx, (size_t) TMAX * K * NOUT * sizeof(float), q4_mem::device);
        void * dyr = ops.alloc(dev_idx, (size_t) TMAX * K * NOUT * sizeof(float), q4_mem::device);
        void * dcol = ops.alloc(dev_idx, (size_t) TMAX * K * sizeof(int32_t), q4_mem::device);
        void * dtil = ops.alloc(dev_idx, 3u * 64u * sizeof(int32_t), q4_mem::device);
        ops.copy(l_fast, dx, hx.data(), hx.size() * sizeof(float));

        q4_wdesc wd{};
        wd.data      = nullptr;
        wd.experts   = static_cast<const uint8_t * const *>(d_eptrs);
        wd.type      = q4::T_NVFP4;
        wd.n_in      = NIN;
        wd.n_out     = NOUT;
        wd.row_bytes = rb;
        wd.scale     = 1.0f;

        bool nvfp4_ok = true;
        std::vector<float> w_row_f(NIN);
        const int test_ts[10] = {1, 15, 16, 17, 31, 32, 33, 63, 64, 65};
        for (int T_cur : test_ts) {
            // Build grouped buckets with duplicate experts (e=0 appears twice on even tokens) and absent expert 3!
            std::vector<int32_t> bucket[NE];
            for (int t = 0; t < T_cur; ++t) {
                const int e0 = (t % 2 == 0) ? 0 : (t % 3);
                const int e1 = (t % 5 == 0) ? 3 : ((t % 2 == 0) ? 0 : 2);
                bucket[e0].push_back(t * K + 0);
                bucket[e1].push_back(t * K + 1);
            }
            std::vector<int32_t> cols, tiles;
            for (int e = 0; e < NE; ++e) {
                const int cnt = (int) bucket[e].size();
                for (int off = 0; off < cnt; off += 64) {
                    const int nc = std::min(64, cnt - off);
                    tiles.push_back(e);
                    tiles.push_back((int) cols.size());
                    tiles.push_back(nc);
                    for (int j = 0; j < nc; ++j) cols.push_back(bucket[e][off + j]);
                }
            }
            const int n_tiles = (int) tiles.size() / 3;
            ops.copy(l_fast, dcol, cols.data(), cols.size() * sizeof(int32_t));
            ops.copy(l_fast, dtil, tiles.data(), tiles.size() * sizeof(int32_t));
            // Pre-fill outputs with non-zero sentinel (-321.0f): present experts MUST overwrite it with the
            // exact CPU reference, while absent expert 3 (nullptr) MUST leave the sentinel untouched!
            const float absent_sentinel = -321.0f;
            std::vector<float> y_init((size_t) T_cur * K * NOUT, absent_sentinel);
            ops.copy(l_fast, dyf, y_init.data(), y_init.size() * sizeof(float));
            ops.copy(l_fast, dyr, y_init.data(), y_init.size() * sizeof(float));

            // Expand X per slot [T_cur*K, NIN].
            std::vector<float> hx_s((size_t) T_cur * K * NIN);
            for (int t = 0; t < T_cur; ++t) {
                for (int k = 0; k < K; ++k) {
                    std::memcpy(hx_s.data() + ((size_t) t * K + k) * NIN, hx.data() + (size_t) t * NIN, NIN * sizeof(float));
                }
            }
            void * dxs = ops.alloc(dev_idx, hx_s.size() * sizeof(float), q4_mem::device);
            ops.copy(l_fast, dxs, hx_s.data(), hx_s.size() * sizeof(float));

            q4a_mm am{};
            am.w           = wd;
            am.x           = static_cast<const float *>(dxs);
            am.ldx         = NIN;
            am.y           = static_cast<float *>(dyf);
            am.ldy         = NOUT;
            am.T           = T_cur * K;
            am.cols        = static_cast<const int32_t *>(dcol);
            am.tiles       = static_cast<const int32_t *>(dtil);
            am.n_tiles     = n_tiles;
            am.max_experts = NE;
            am.epi         = q4_epi_scale;
            am.alpha       = 0.5f;
            ops.mm(l_fast, am);

            am.y = static_cast<float *>(dyr);
            ops.mm(l_rep, am);
            ops.sync(l_fast);

            std::vector<float> hyf((size_t) T_cur * K * NOUT), hyr((size_t) T_cur * K * NOUT);
            ops.copy(l_fast, hyf.data(), dyf, hyf.size() * sizeof(float));
            ops.copy(l_fast, hyr.data(), dyr, hyr.size() * sizeof(float));
            ops.sync(l_fast);
            ops.release(dev_idx, dxs, q4_mem::device);

            const Metrics m = compare(hyf, hyr, (size_t) T_cur * K * NOUT);
            if (m.non_fin != 0 || m.max_abs > 5e-2 || m.cos < 0.999) nvfp4_ok = false;

            // Spot-check against independent CPU NVFP4 dequantizer across rows {0, NOUT/2, NOUT-1}
            // (present experts MUST overwrite sentinel with exact ref; absent expert 3 MUST stay at sentinel!).
            for (int t : {0, T_cur - 1}) {
                const int es[2] = {(t % 2 == 0) ? 0 : (t % 3), (t % 5 == 0) ? 3 : ((t % 2 == 0) ? 0 : 2)};
                for (int k = 0; k < 2; ++k) {
                    const int e = es[k];
                    for (int r : {0, NOUT / 2, NOUT - 1}) {
                        const float got_r = hyf[((size_t) t * K + k) * NOUT + r];
                        if (e == 3) {
                            if (got_r != absent_sentinel) nvfp4_ok = false;
                        } else {
                            dequant_nvfp4_row(hw.data() + ((size_t) e * NOUT + r) * rb, NIN, w_row_f.data());
                            double ref = 0.0;
                            for (int c = 0; c < NIN; ++c) ref += (double) w_row_f[c] * (double) hx[(size_t) t * NIN + c];
                            ref *= 0.5;
                            if (std::fabs((double) got_r - ref) > 5e-2) nvfp4_ok = false;
                        }
                    }
                }
            }
        }

        // P1.11 + N1.4 + N1.5 bounds sentinel test (independent single-fault cases!):
        //   1) max_experts == 0 with tiles != nullptr MUST throw cleanly!
        //   2) Physically padded 5th expert (distinctive non-zero weights at index NE=4) with logical
        //      max_experts == NE (4) and VALID slots cols={0,1}: e==NE MUST leave sentinel untouched
        //      (a missing expert guard would compute a real non-sentinel result!).
        //   3) Independently vary e==-1, out-of-range col0, and invalid slots cols={-1, 99999} with valid e=0.
        bool bounds_ok = true;
        {
            // Physically allocate a 5th expert with distinctive non-zero weights and 5-entry table.
            std::vector<uint8_t> hw_pad((size_t) NOUT * rb, 0x77u);
            for (int r = 0; r < NOUT; ++r) {
                for (int b = 0; b < NIN / 64; ++b) {
                    uint8_t * blk = hw_pad.data() + ((size_t) r * rb) + (size_t) b * 36u;
                    for (int s = 0; s < 4; ++s) blk[s] = 0x54u;
                }
            }
            void * dw_pad = ops.alloc(dev_idx, hw_pad.size(), q4_mem::device);
            ops.copy(l_fast, dw_pad, hw_pad.data(), hw_pad.size());
            const uint8_t * h_eptrs_pad[NE + 1] = {
                h_eptrs[0], h_eptrs[1], h_eptrs[2], h_eptrs[3], static_cast<const uint8_t *>(dw_pad)};
            void * d_eptrs_pad = ops.alloc(dev_idx, sizeof(h_eptrs_pad), q4_mem::device);
            ops.copy(l_fast, d_eptrs_pad, h_eptrs_pad, sizeof(h_eptrs_pad));

            q4_wdesc wd_pad = wd;
            wd_pad.experts = static_cast<const uint8_t * const *>(d_eptrs_pad);

            const std::vector<int32_t> good_cols = {0, 1};
            const std::vector<int32_t> bad_cols  = {-1, 2};  // cols[1] == T (2) -> writes canary row 2 if unguarded!
            const std::vector<int32_t> t_oob_e   = {NE, 0, 1};
            const std::vector<int32_t> t_neg_e   = {-1, 0, 1};
            const std::vector<int32_t> t_bad_c0  = {0, -5, 1,  0, 2, 1};
            const std::vector<int32_t> t_ok_e    = {0, 0, 2};
            // N1.5: Canary-guard 2 rows AFTER logical T=2 output (4 * NOUT floats total)!
            const size_t nv_can_el = (size_t) 4 * (size_t) NOUT;
            std::vector<float> sent(nv_can_el, -555.0f);

            q4a_mm am{};
            am.w = wd_pad; am.x = static_cast<const float *>(dx); am.ldx = NIN;
            am.y = static_cast<float *>(dyf); am.ldy = NOUT; am.T = 2;
            am.cols = static_cast<const int32_t *>(dcol);
            am.tiles = static_cast<const int32_t *>(dtil);
            am.n_tiles = 1;
            am.max_experts = 0;
            ops.copy(l_fast, dcol, good_cols.data(), good_cols.size() * sizeof(int32_t));
            ops.copy(l_fast, dtil, t_oob_e.data(), t_oob_e.size() * sizeof(int32_t));
            bool zero_me_threw = false;
            try { ops.mm(l_fast, am); } catch (...) { zero_me_threw = true; }
            if (!zero_me_threw) bounds_ok = false;

            auto check_untouched = [&](const std::vector<int32_t> & c_vec,
                                       const std::vector<int32_t> & t_vec) {
                am.max_experts = NE;
                am.n_tiles     = (int32_t) (t_vec.size() / 3u);
                for (const q4_launch & l_cur : {l_fast, l_rep}) {
                    ops.copy(l_cur, dcol, c_vec.data(), c_vec.size() * sizeof(int32_t));
                    ops.copy(l_cur, dtil, t_vec.data(), t_vec.size() * sizeof(int32_t));
                    ops.copy(l_cur, dyf, sent.data(), sent.size() * sizeof(float));
                    ops.mm(l_cur, am);
                    ops.sync(l_cur);
                    std::vector<float> got(nv_can_el, 0.0f);
                    ops.copy(l_cur, got.data(), dyf, got.size() * sizeof(float));
                    ops.sync(l_cur);
                    if (got != sent) bounds_ok = false;
                }
            };
            check_untouched(good_cols, t_oob_e);   // physically valid 5th expert, valid slot, e==NE blocked!
            check_untouched(good_cols, t_neg_e);   // negative expert with valid slot blocked!
            check_untouched(good_cols, t_bad_c0);  // out-of-range col0 with valid expert & slot blocked!
            check_untouched(bad_cols,  t_ok_e);    // invalid gathered slots (incl. cols[1]==T) blocked; canary rows untouched!

            // Positive control with good_cols & t_ok_e: rows 0..1 written non-sentinel, canary rows 2..3 untouched!
            am.max_experts = NE; am.n_tiles = 1;
            for (const q4_launch & l_cur : {l_fast, l_rep}) {
                ops.copy(l_cur, dcol, good_cols.data(), good_cols.size() * sizeof(int32_t));
                ops.copy(l_cur, dtil, t_ok_e.data(), t_ok_e.size() * sizeof(int32_t));
                ops.copy(l_cur, dyf, sent.data(), sent.size() * sizeof(float));
                ops.mm(l_cur, am);
                ops.sync(l_cur);
                std::vector<float> got(nv_can_el, 0.0f);
                ops.copy(l_cur, got.data(), dyf, got.size() * sizeof(float));
                ops.sync(l_cur);
                bool wrote_01 = false;
                for (size_t i = 0; i < (size_t) 2 * NOUT; ++i) if (got[i] != -555.0f) { wrote_01 = true; break; }
                for (size_t i = (size_t) 2 * NOUT; i < nv_can_el; ++i) if (got[i] != -555.0f) bounds_ok = false;
                if (!wrote_01) bounds_ok = false;
            }

            ops.release(dev_idx, dw_pad, q4_mem::device);
            ops.release(dev_idx, d_eptrs_pad, q4_mem::device);
        }
        check(nvfp4_ok && bounds_ok,
              "P1.11/N1.4/N1.5 NVFP4 tiles T=1..65 + physically padded 5th expert e==NE (valid slot) + independent slot/col0 checks");

        ops.release(dev_idx, dw_all, q4_mem::device);
        ops.release(dev_idx, d_eptrs, q4_mem::device);
        ops.release(dev_idx, dx, q4_mem::device);
        ops.release(dev_idx, dyf, q4_mem::device);
        ops.release(dev_idx, dyr, q4_mem::device);
        ops.release(dev_idx, dcol, q4_mem::device);
        ops.release(dev_idx, dtil, q4_mem::device);
    }

    // -------------------------------------------------------------------------
    // 5i. P2.1 + N1.5: Isolated T=1 IQ2_XXS GU (+ separate padded-stride refusal)
    //     & T=1 Q6_K 128x128 head_mm parity vs canonical & CPU reference.
    // -------------------------------------------------------------------------
    {
        Rng rng(0x5099aabbull + (uint64_t) dev_idx);
        // 5i-1: T=1 IQ2_XXS GU
        const int T = 1, NE = 4, K = 2, NIN = 256, NOUT = 64;
        const size_t rb = q4::row_bytes(q4::T_IQ2_XXS, NIN);  // 66 bytes
        std::vector<uint8_t> wg((size_t) NE * NOUT * rb), wu((size_t) NE * NOUT * rb);
        for (int e = 0; e < NE; ++e) {
            for (int r = 0; r < NOUT; ++r) {
                uint8_t * bg = wg.data() + ((size_t) e * NOUT + r) * rb;
                uint8_t * bu = wu.data() + ((size_t) e * NOUT + r) * rb;
                const uint16_t dg = f32_to_f16(0.05f), du = f32_to_f16(0.05f);
                std::memcpy(bg, &dg, 2); std::memcpy(bu, &du, 2);
                for (size_t j = 2; j < rb; ++j) {
                    bg[j] = (uint8_t) (rng.u32() & 0xffu);
                    bu[j] = (uint8_t) (rng.u32() & 0xffu);
                }
            }
        }
        std::vector<float>   hx(NIN);
        for (auto & v : hx) v = rng.uniform(-1.0f, 1.0f);
        std::vector<int32_t> hsel = {0, 2};
        void * dx   = ops.alloc(dev_idx, hx.size() * sizeof(float), q4_mem::device);
        void * dsel = ops.alloc(dev_idx, hsel.size() * sizeof(int32_t), q4_mem::device);
        void * dwg  = ops.alloc(dev_idx, wg.size(), q4_mem::device);
        void * dwu  = ops.alloc(dev_idx, wu.size(), q4_mem::device);
        void * dyf  = ops.alloc(dev_idx, (size_t) T * K * NOUT * sizeof(float), q4_mem::device);
        void * dyr  = ops.alloc(dev_idx, (size_t) T * K * NOUT * sizeof(float), q4_mem::device);
        ops.copy(l_fast, dx, hx.data(), hx.size() * sizeof(float));
        ops.copy(l_fast, dsel, hsel.data(), hsel.size() * sizeof(int32_t));
        ops.copy(l_fast, dwg, wg.data(), wg.size());
        ops.copy(l_fast, dwu, wu.data(), wu.size());

        q4a_hy4 a{};
        a.op = q4_hy4_moe_gu_clamp; a.T = T; a.n_expert = NE; a.top_k = K; a.clamp_limit = 7.0f;
        a.x = static_cast<const float *>(dx); a.sel_idx = static_cast<int32_t *>(dsel);
        a.w_g.data = static_cast<const uint8_t *>(dwg); a.w_g.n_in = NIN; a.w_g.n_out = NOUT;
        a.w_g.row_bytes = rb; a.w_g.expert_stride = (uint64_t) NOUT * rb; a.w_g.type = q4::T_IQ2_XXS;
        a.w_u = a.w_g; a.w_u.data = static_cast<const uint8_t *>(dwu);
        a.mode = 1; a.out = static_cast<float *>(dyf);
        ops.hy4_ext(l_fast, a);
        a.mode = 0; a.out = static_cast<float *>(dyr);
        ops.hy4_ext(l_rep, a);
        ops.sync(l_fast);

        std::vector<float> hyf((size_t) T * K * NOUT), hyr((size_t) T * K * NOUT);
        ops.copy(l_fast, hyf.data(), dyf, hyf.size() * sizeof(float));
        ops.copy(l_fast, hyr.data(), dyr, hyr.size() * sizeof(float));
        ops.sync(l_fast);
        const Metrics miq = compare(hyf, hyr, (size_t) T * K * NOUT);

        // P2.1:
        //   1) Valid differently-padded w_g (rb+16) & w_u (rb+32) MUST succeed and match unpadded reference!
        //   2) Malformed w_u stride, output/x alias, table-entry overlap (w_g.experts[0]==out),
        //      and T_Q4_0 prequantized x2 final-scale-byte overlap / misalignment / short backing MUST throw!
        bool stride_refused = true;
        {
            const size_t rb_g_pad = rb + 16u, rb_u_pad = rb + 32u;
            std::vector<uint8_t> wg_pad((size_t) NE * NOUT * rb_g_pad, 0u);
            std::vector<uint8_t> wu_pad((size_t) NE * NOUT * rb_u_pad, 0u);
            for (int e = 0; e < NE; ++e) {
                for (int r = 0; r < NOUT; ++r) {
                    std::memcpy(wg_pad.data() + ((size_t) e * NOUT + r) * rb_g_pad,
                                wg.data() + ((size_t) e * NOUT + r) * rb, rb);
                    std::memcpy(wu_pad.data() + ((size_t) e * NOUT + r) * rb_u_pad,
                                wu.data() + ((size_t) e * NOUT + r) * rb, rb);
                }
            }
            void * dwg_p = ops.alloc(dev_idx, wg_pad.size(), q4_mem::device);
            void * dwu_p = ops.alloc(dev_idx, wu_pad.size(), q4_mem::device);
            ops.copy(l_fast, dwg_p, wg_pad.data(), wg_pad.size());
            ops.copy(l_fast, dwu_p, wu_pad.data(), wu_pad.size());
            q4a_hy4 a_pad = a;
            a_pad.mode = 1;
            a_pad.w_g.data = static_cast<const uint8_t *>(dwg_p);
            a_pad.w_g.row_bytes = rb_g_pad; a_pad.w_g.expert_stride = (uint64_t) NOUT * rb_g_pad;
            a_pad.w_u.data = static_cast<const uint8_t *>(dwu_p);
            a_pad.w_u.row_bytes = rb_u_pad; a_pad.w_u.expert_stride = (uint64_t) NOUT * rb_u_pad;
            a_pad.out = static_cast<float *>(dyf);
            ops.fill(l_fast, dyf, 0, (size_t) T * K * NOUT * sizeof(float));
            try {
                ops.hy4_ext(l_fast, a_pad);
                ops.sync(l_fast);
                std::vector<float> hyp((size_t) T * K * NOUT);
                ops.copy(l_fast, hyp.data(), dyf, hyp.size() * sizeof(float));
                ops.sync(l_fast);
                const Metrics mp = compare(hyp, hyr, (size_t) T * K * NOUT);
                if (mp.non_fin != 0 || mp.cos < 0.999) stride_refused = false;
            } catch (...) {
                stride_refused = false;
            }
            ops.release(dev_idx, dwg_p, q4_mem::device);
            ops.release(dev_idx, dwu_p, q4_mem::device);

            q4a_hy4 a_bad = a;
            a_bad.mode = 1;
            a_bad.w_u.row_bytes = rb + 16u;
            a_bad.w_u.expert_stride = (uint64_t) NOUT * rb;
            q4a_hy4 a_alias = a;
            a_alias.mode = 1;
            a_alias.out = const_cast<float *>(a.x);
            bool pub_bad_threw = false, pub_alias_threw = false;
            try { ops.hy4_ext(l_fast, a_bad); } catch (...) { pub_bad_threw = true; }
            try { ops.hy4_ext(l_fast, a_alias); } catch (...) { pub_alias_threw = true; }
            if (!pub_bad_threw || !pub_alias_threw) stride_refused = false;
            if (is_hip) {
                void * st_tmp = stream_create(dev_idx);
                if (try_hy4_moe_gu_clamp_rdna(st_tmp, a_bad, true) ||
                    try_hy4_moe_gu_clamp_rdna(st_tmp, a_alias, true)) {
                    stride_refused = false;
                }
                stream_destroy(dev_idx, st_tmp);
            }

            // Table-entry overlap (host-uploaded, D2D-updated unknown, >16 KiB mirror limit,
            // R1.1 two-queue A -> B -> A pinned race, AND P2.1 graph-replayed D2D alias!)
            // PLUS valid disjoint controls for D2D, >16 KiB, and synced pinned, with distinct error-reason checks!
            const uint8_t * bad_tbl[4] = {
                reinterpret_cast<const uint8_t *>(dyf),
                static_cast<const uint8_t *>(dwg) + (size_t) NOUT * rb,
                static_cast<const uint8_t *>(dwg) + 2u * (size_t) NOUT * rb,
                static_cast<const uint8_t *>(dwg) + 3u * (size_t) NOUT * rb};
            const uint8_t * bad_tbl_s1[4] = {
                static_cast<const uint8_t *>(dwg),
                reinterpret_cast<const uint8_t *>(dyf),
                static_cast<const uint8_t *>(dwg) + 2u * (size_t) NOUT * rb,
                static_cast<const uint8_t *>(dwg) + 3u * (size_t) NOUT * rb};
            const uint8_t * good_tbl[4] = {
                static_cast<const uint8_t *>(dwg),
                static_cast<const uint8_t *>(dwg) + (size_t) NOUT * rb,
                static_cast<const uint8_t *>(dwg) + 2u * (size_t) NOUT * rb,
                static_cast<const uint8_t *>(dwg) + 3u * (size_t) NOUT * rb};
            void * d_good_tbl = ops.alloc(dev_idx, sizeof(good_tbl), q4_mem::device);
            void * d_bad_tbl  = ops.alloc(dev_idx, sizeof(bad_tbl), q4_mem::device);
            void * d_bad_s1   = ops.alloc(dev_idx, sizeof(bad_tbl_s1), q4_mem::device);
            void * d_d2d_tbl  = ops.alloc(dev_idx, sizeof(bad_tbl), q4_mem::device);
            void * d_big_tbl  = ops.alloc(dev_idx, 32768u, q4_mem::device);  // >16 KiB shadow mirror cap!
            void * hp_race    = ops.alloc(dev_idx, sizeof(bad_tbl), q4_mem::host_pinned);
            void * d_race_tbl = ops.alloc(dev_idx, sizeof(bad_tbl), q4_mem::device);
            ops.copy(l_fast, d_good_tbl, good_tbl, sizeof(good_tbl));
            ops.copy(l_fast, d_bad_tbl, bad_tbl, sizeof(bad_tbl));
            ops.copy(l_fast, d_bad_s1, bad_tbl_s1, sizeof(bad_tbl_s1));

            q4a_hy4 a_tbl_ov = a;
            a_tbl_ov.w_g.data = nullptr;
            a_tbl_ov.out = static_cast<float *>(dyf);

            // Valid disjoint positive controls: D2D, >16 KiB, and synced pinned MUST ALL succeed!
            try {
                ops.copy(l_fast, d_d2d_tbl, d_good_tbl, sizeof(good_tbl));
                a_tbl_ov.w_g.experts = static_cast<const uint8_t * const *>(d_d2d_tbl);
                ops.hy4_ext(l_fast, a_tbl_ov);
                ops.copy(l_fast, d_big_tbl, good_tbl, sizeof(good_tbl));
                a_tbl_ov.w_g.experts = static_cast<const uint8_t * const *>(d_big_tbl);
                ops.hy4_ext(l_fast, a_tbl_ov);
                std::memcpy(hp_race, good_tbl, sizeof(good_tbl));
                ops.sync(l_fast);
                ops.copy(l_fast, d_race_tbl, hp_race, sizeof(good_tbl));
                a_tbl_ov.w_g.experts = static_cast<const uint8_t * const *>(d_race_tbl);
                ops.hy4_ext(l_fast, a_tbl_ov);
                ops.sync(l_fast);
            } catch (...) {
                stride_refused = false;
            }

            auto expect_alias_err = [&](const q4_launch & l_chk, const void * tbl_ptr) -> bool {
                a_tbl_ov.w_g.experts = static_cast<const uint8_t * const *>(tbl_ptr);
                try {
                    ops.hy4_ext(l_chk, a_tbl_ov);
                } catch (const std::exception & ex) {
                    const std::string msg = ex.what();
                    return msg.find("alias") != std::string::npos || msg.find("overlap") != std::string::npos;
                }
                return false;
            };
            ops.copy(l_fast, d_d2d_tbl, d_bad_tbl, sizeof(bad_tbl));  // D2D -> shadow unknown!
            ops.copy(l_fast, d_big_tbl, bad_tbl, sizeof(bad_tbl));    // >16 KiB -> no shadow!
            std::memcpy(hp_race, good_tbl, sizeof(good_tbl));
            ops.copy(l_fast, hp_race, d_bad_tbl, sizeof(bad_tbl));
            ops.copy(l_fast, d_race_tbl, hp_race, sizeof(bad_tbl));

            const bool tbl_ov_threw  = expect_alias_err(l_fast, d_bad_tbl);
            const bool d2d_ov_threw  = expect_alias_err(l_fast, d_d2d_tbl);
            const bool big_ov_threw  = expect_alias_err(l_fast, d_big_tbl);
            const bool race_ov_threw = expect_alias_err(l_fast, d_race_tbl);

            // R1.1 / N1.5: Two-queue A -> B -> A sequence with deterministically held-outstanding Queue B:
            //   Enqueue heavy fills on Queue B BEFORE B writes slot 1 (alias dyf!) into hp_race, then A writes
            //   slot 0 (good), sync ONLY Queue A -> verify Queue B's event is STILL in-flight (or pending epoch
            //   unmet) so copy(l_qB, d_race_tbl, hp_race) MUST mark mirror unknown and reject the alias!
            q4_launch l_qB{dev_idx, q4_queue_copy, l_fast.mode};
            void * d_hold_b = ops.alloc(dev_idx, 32u << 20, q4_mem::device);
            ops.sync(l_fast);
            ops.sync(l_qB);
            std::memcpy(hp_race, good_tbl, sizeof(good_tbl));
            ops.copy(l_fast, hp_race, d_good_tbl, sizeof(const uint8_t *));
            for (int hf = 0; hf < 16; ++hf) ops.fill(l_qB, d_hold_b, hf & 0xff, 32u << 20);
            ops.copy(l_qB, static_cast<uint8_t *>(hp_race) + sizeof(const uint8_t *),
                     static_cast<const uint8_t *>(d_bad_s1) + sizeof(const uint8_t *), sizeof(const uint8_t *));
            const int ev_b_hold = ops.event_record(l_qB);
            ops.copy(l_fast, hp_race, d_good_tbl, sizeof(const uint8_t *));
            ops.sync(l_fast);  // Sync ONLY Queue A (NOT Queue B!)
            const bool qb_still_inflight = !ops.event_done(ev_b_hold);
            ops.copy(l_qB, d_race_tbl, hp_race, sizeof(bad_tbl));
            const bool r11_two_queue_threw = expect_alias_err(l_qB, d_race_tbl);
            ops.sync(l_qB);
            ops.event_free(ev_b_hold);
            ops.release(dev_idx, d_hold_b, q4_mem::device);
            // Control: write good_tbl on B, sync BOTH A & B, upload to d_race_tbl -> MUST succeed!
            bool r11_synced_ctrl_ok = true;
            try {
                ops.copy(l_qB, hp_race, d_good_tbl, sizeof(good_tbl));
                ops.sync(l_fast);
                ops.sync(l_qB);
                ops.copy(l_fast, d_race_tbl, hp_race, sizeof(good_tbl));
                a_tbl_ov.w_g.experts = static_cast<const uint8_t * const *>(d_race_tbl);
                ops.hy4_ext(l_fast, a_tbl_ov);
                ops.sync(l_fast);
            } catch (...) {
                r11_synced_ctrl_ok = false;
            }

            // P2.1: Capture D2D alias copy in a graph (BOTH single-queue AND event-joined cross-queue A->B->A!):
            //       upload valid disjoint table + eager succeeds -> replay captured graph -> MUST reject alias!
            bool p21_graph_replay_ok = true;
            bool p21_joined_replay_ok = true;
            if (di.graphs) {
                ops.sync(l_fast);
                ops.graph_begin(l_fast);
                ops.copy(l_fast, d_d2d_tbl, d_bad_tbl, sizeof(bad_tbl));
                const int g_alias = ops.graph_end(l_fast);
                // Overwrite d_d2d_tbl eagerly with valid disjoint host table -> populates shadow!
                ops.copy(l_fast, d_d2d_tbl, good_tbl, sizeof(good_tbl));
                a_tbl_ov.w_g.experts = static_cast<const uint8_t * const *>(d_d2d_tbl);
                try {
                    ops.hy4_ext(l_fast, a_tbl_ov);
                    ops.sync(l_fast);
                } catch (...) {
                    p21_graph_replay_ok = false;
                }
                // Replay captured D2D alias graph -> MUST invalidate host mirror on d_d2d_tbl!
                ops.graph_launch(l_fast, g_alias);
                if (!expect_alias_err(l_fast, d_d2d_tbl)) p21_graph_replay_ok = false;
                ops.sync(l_fast);
                ops.graph_free(g_alias);

                // P2.1 / N1.5 Event-joined cross-queue capture: begin(A) -> ev1=record(A) -> wait(B, ev1) ->
                // copy(B, d_d2d_tbl, d_bad_tbl) -> ev2=record(B) -> wait(A, ev2) -> end(A)!
                // On HIP, event-joined stream capture MUST succeed and replay MUST invalidate d_d2d_tbl;
                // on non-HIP backends without cross-queue capture, an explicit capture refusal reason is required.
                ops.sync(l_fast);
                ops.sync(l_qB);
                int g_joined = -1;
                int ev_j1 = -1, ev_j2 = -1;
                bool joined_captured = false;
                std::string joined_err;
                try {
                    ops.graph_begin(l_fast);
                    ev_j1 = ops.event_record(l_fast);
                    ops.event_wait(l_qB, ev_j1);
                    ops.copy(l_qB, d_d2d_tbl, d_bad_tbl, sizeof(bad_tbl));
                    ev_j2 = ops.event_record(l_qB);
                    ops.event_wait(l_fast, ev_j2);
                    g_joined = ops.graph_end(l_fast);
                    joined_captured = (g_joined >= 0);
                } catch (const std::exception & ex) {
                    joined_captured = false;
                    joined_err = ex.what();
                } catch (...) {
                    joined_captured = false;
                }
                if (ev_j1 >= 0) { try { ops.event_free(ev_j1); } catch (...) {} }
                if (ev_j2 >= 0) { try { ops.event_free(ev_j2); } catch (...) {} }
                if (joined_captured) {
                    ops.copy(l_fast, d_d2d_tbl, good_tbl, sizeof(good_tbl));
                    a_tbl_ov.w_g.experts = static_cast<const uint8_t * const *>(d_d2d_tbl);
                    try {
                        ops.hy4_ext(l_fast, a_tbl_ov);
                        ops.sync(l_fast);
                    } catch (...) {
                        p21_joined_replay_ok = false;
                    }
                    ops.graph_launch(l_fast, g_joined);
                    if (!expect_alias_err(l_fast, d_d2d_tbl)) p21_joined_replay_ok = false;
                    ops.sync(l_fast);
                    ops.graph_free(g_joined);
                } else if (is_hip) {
                    std::printf("    [5i-1 P2.1 diag] HIP event-joined capture unexpectedly failed: %s\n",
                                joined_err.c_str());
                    p21_joined_replay_ok = false;
                } else if (joined_err.empty() ||
                           (joined_err.find("graph") == std::string::npos &&
                            joined_err.find("capture") == std::string::npos &&
                            joined_err.find("stream") == std::string::npos &&
                            joined_err.find("event") == std::string::npos)) {
                    std::printf("    [5i-1 P2.1 diag] non-HIP joined capture lacked explicit refusal reason: %s\n",
                                joined_err.c_str());
                    p21_joined_replay_ok = false;
                }
            }

            if (!tbl_ov_threw || !d2d_ov_threw || !big_ov_threw || !race_ov_threw || !qb_still_inflight ||
                !r11_two_queue_threw || !r11_synced_ctrl_ok || !p21_graph_replay_ok || !p21_joined_replay_ok) {
                std::printf("    [5i-1 tbl diag] tbl=%d d2d=%d big=%d race=%d qbh=%d r11=%d r11c=%d p21g=%d p21j=%d\n",
                            tbl_ov_threw ? 1 : 0, d2d_ov_threw ? 1 : 0, big_ov_threw ? 1 : 0,
                            race_ov_threw ? 1 : 0, qb_still_inflight ? 1 : 0,
                            r11_two_queue_threw ? 1 : 0, r11_synced_ctrl_ok ? 1 : 0,
                            p21_graph_replay_ok ? 1 : 0, p21_joined_replay_ok ? 1 : 0);
                stride_refused = false;
            }
            ops.release(dev_idx, d_good_tbl, q4_mem::device);
            ops.release(dev_idx, d_bad_tbl, q4_mem::device);
            ops.release(dev_idx, d_bad_s1, q4_mem::device);
            ops.release(dev_idx, d_d2d_tbl, q4_mem::device);
            ops.release(dev_idx, d_big_tbl, q4_mem::device);
            ops.release(dev_idx, d_race_tbl, q4_mem::device);
            ops.release(dev_idx, hp_race, q4_mem::host_pinned);

            // P2.1 / N1.5: T_Q4_0 prequantized x2 view alignment, exact capacity (+/-1 B),
            // 16-byte aligned overlap control, and final-scale-byte overlap with distinct error reasons!
            const size_t q4_rb = q4::row_bytes(q4::T_Q4_0, NIN);
            std::vector<uint8_t> wg4((size_t) NE * NOUT * q4_rb, 0u), wu4((size_t) NE * NOUT * q4_rb, 0u);
            void * dwg4 = ops.alloc(dev_idx, wg4.size(), q4_mem::device);
            void * dwu4 = ops.alloc(dev_idx, wu4.size(), q4_mem::device);
            ops.copy(l_fast, dwg4, wg4.data(), wg4.size());
            ops.copy(l_fast, dwu4, wu4.data(), wu4.size());
            // Packed x2 layout: T*NIN bytes of int8 + 2 * T * (NIN/32) floats of scales/sums.
            const size_t x2_need_b = (size_t) T * (size_t) NIN + 2u * (size_t) T * (size_t) (NIN / 32) * sizeof(float);
            const size_t x2_alloc_b = x2_need_b + (size_t) T * K * NOUT * sizeof(float) + 64u;
            void * dx2_big   = ops.alloc(dev_idx, x2_alloc_b, q4_mem::device);
            void * dx2_exact = ops.alloc(dev_idx, x2_need_b, q4_mem::device);
            void * dx2_short = ops.alloc(dev_idx, x2_need_b - 1u, q4_mem::device);
            ops.fill(l_fast, dx2_big, 0, x2_alloc_b);
            ops.fill(l_fast, dx2_exact, 0, x2_need_b);
            q4a_hy4 aq4 = a;
            aq4.mode = 1;
            aq4.w_g.type = q4::T_Q4_0; aq4.w_g.row_bytes = q4_rb; aq4.w_g.expert_stride = (uint64_t) NOUT * q4_rb;
            aq4.w_g.data = static_cast<const uint8_t *>(dwg4);
            aq4.w_u = aq4.w_g; aq4.w_u.data = static_cast<const uint8_t *>(dwu4);
            aq4.x2 = static_cast<const float *>(dx2_exact);
            // (a) Disjoint exact-size x2 succeeds:
            aq4.out = static_cast<float *>(dyf);
            try { ops.hy4_ext(l_fast, aq4); ops.sync(l_fast); } catch (...) { stride_refused = false; }
            // (b1) 16-byte aligned overlap control (out starts 16-byte aligned INSIDE x2): MUST report alias/overlap!
            aq4.x2 = static_cast<const float *>(dx2_big);
            const size_t aligned_ov_off = (x2_need_b - 16u) & ~(size_t) 15u;
            q4a_hy4 aq4_ov_al = aq4;
            aq4_ov_al.out = reinterpret_cast<float *>(static_cast<uint8_t *>(dx2_big) + aligned_ov_off);
            bool x2_ov_al_threw = false;
            try {
                ops.hy4_ext(l_fast, aq4_ov_al);
            } catch (const std::exception & ex) {
                const std::string msg = ex.what();
                x2_ov_al_threw = (msg.find("alias") != std::string::npos || msg.find("overlap") != std::string::npos);
            }
            // (b2) Exact last packed scale byte overlap (out starts 1 byte BEFORE end of x2) MUST report alias/overlap!
            q4a_hy4 aq4_ov = aq4;
            aq4_ov.out = reinterpret_cast<float *>(static_cast<uint8_t *>(dx2_big) + x2_need_b - 1u);
            bool x2_ov_threw = false;
            try {
                ops.hy4_ext(l_fast, aq4_ov);
            } catch (const std::exception & ex) {
                const std::string msg = ex.what();
                x2_ov_threw = (msg.find("alias") != std::string::npos || msg.find("overlap") != std::string::npos);
            }
            // (c) Misaligned x2 (+4 bytes, violating 16B alignment) MUST report align!
            q4a_hy4 aq4_mis = aq4;
            aq4_mis.x2 = reinterpret_cast<const float *>(static_cast<const uint8_t *>(dx2_big) + 4u);
            bool x2_mis_threw = false;
            try {
                ops.hy4_ext(l_fast, aq4_mis);
            } catch (const std::exception & ex) {
                const std::string msg = ex.what();
                x2_mis_threw = (msg.find("align") != std::string::npos);
            }
            // (d) Short x2 backing (x2_need_b - 1 byte) MUST report short/smaller/backing!
            q4a_hy4 aq4_sh = aq4;
            aq4_sh.x2 = static_cast<const float *>(dx2_short);
            bool x2_sh_threw = false;
            try {
                ops.hy4_ext(l_fast, aq4_sh);
            } catch (const std::exception & ex) {
                const std::string msg = ex.what();
                x2_sh_threw = (msg.find("short") != std::string::npos || msg.find("smaller") != std::string::npos ||
                               msg.find("backing") != std::string::npos || msg.find("size") != std::string::npos);
            }
            if (!x2_ov_al_threw || !x2_ov_threw || !x2_mis_threw || !x2_sh_threw) {
                std::printf("    [5i-1 diag] x2_ov_al=%d x2_ov=%d x2_mis=%d x2_sh=%d\n",
                            x2_ov_al_threw ? 1 : 0, x2_ov_threw ? 1 : 0, x2_mis_threw ? 1 : 0, x2_sh_threw ? 1 : 0);
                stride_refused = false;
            }
            ops.release(dev_idx, dwg4, q4_mem::device);
            ops.release(dev_idx, dwu4, q4_mem::device);
            ops.release(dev_idx, dx2_big, q4_mem::device);
            ops.release(dev_idx, dx2_exact, q4_mem::device);
            ops.release(dev_idx, dx2_short, q4_mem::device);
        }
        check(miq.non_fin == 0 && miq.cos >= 0.999 && miq.rel_l2 < 0.05 && stride_refused,
              "P2.1/R1.1/N1.5 T=1 IQ2_XXS GU: padded, w_u stride, D2D/>16K/pinned-race table alias & Q4_0 x2 +/-1 B");

        ops.release(dev_idx, dx, q4_mem::device);
        ops.release(dev_idx, dsel, q4_mem::device);
        ops.release(dev_idx, dwg, q4_mem::device);
        ops.release(dev_idx, dwu, q4_mem::device);
        ops.release(dev_idx, dyf, q4_mem::device);
        ops.release(dev_idx, dyr, q4_mem::device);

        // 5i-2: T=1, T=16, T=32 Q6_K 128x128 head_mm with observed WMMA route verification on RDNA32 + alias throw!
        {
            const int H = 4, HNIN = 256, HNOUT = 128, HTMAX = 32;
            const size_t q6_rb = q4::row_bytes(q4::T_Q6_K, HNIN);
            std::vector<uint8_t> hq6((size_t) H * HNOUT * q6_rb, 0u);
            for (int h = 0; h < H; ++h) {
                for (int r = 0; r < HNOUT; ++r) {
                    uint8_t * blk = hq6.data() + ((size_t) h * HNOUT + r) * q6_rb;
                    for (int i = 0; i < 192; ++i) blk[i] = (uint8_t) (rng.u32() & 0xffu);
                    for (int i = 0; i < 16; ++i) blk[192 + i] = (uint8_t) (int8_t) ((i & 1) ? 17 : -13);
                    const uint16_t d16 = f32_to_f16(0.05f);
                    std::memcpy(blk + 208, &d16, 2);
                }
            }
            std::vector<float> hxh((size_t) HTMAX * H * HNIN);
            for (auto & v : hxh) v = rng.uniform(-1.0f, 1.0f);
            void * dxh  = ops.alloc(dev_idx, hxh.size() * sizeof(float), q4_mem::device);
            void * dwh  = ops.alloc(dev_idx, hq6.size(), q4_mem::device);
            void * dyhf_direct = ops.alloc(dev_idx, (size_t) HTMAX * H * HNOUT * sizeof(float), q4_mem::device);
            void * dyhf = ops.alloc(dev_idx, (size_t) HTMAX * H * HNOUT * sizeof(float), q4_mem::device);
            void * dyhr = ops.alloc(dev_idx, (size_t) HTMAX * H * HNOUT * sizeof(float), q4_mem::device);
            ops.copy(l_fast, dxh, hxh.data(), hxh.size() * sizeof(float));
            ops.copy(l_fast, dwh, hq6.data(), hq6.size());

            bool head_all_ok = true;
            std::vector<float> wdeq(HNIN);
            for (int T_cur : {1, 16, 32}) {
                const size_t n_el = (size_t) T_cur * (size_t) H * (size_t) HNOUT;
                const std::vector<float> poison_h(n_el, -888.0f);
                q4a_hy4 hm{};
                hm.op = q4_hy4_head_mm; hm.T = T_cur; hm.H = H; hm.ldx_h = HNIN; hm.ldy_h = HNOUT;
                hm.w_g.data = static_cast<const uint8_t *>(dwh); hm.w_g.n_in = HNIN; hm.w_g.n_out = HNOUT;
                hm.w_g.row_bytes = q6_rb; hm.w_g.expert_stride = (uint64_t) HNOUT * q6_rb; hm.w_g.type = q4::T_Q6_K;
                hm.x = static_cast<const float *>(dxh);
                hm.mode = 1;

                // Capture direct WMMA output into a SEPARATE poisoned buffer BEFORE public ops.hy4_ext runs!
                std::vector<float> hyhf_dir;
                if (is_rdna32 && T_cur >= 16) {
                    ops.copy(l_fast, dyhf_direct, poison_h.data(), n_el * sizeof(float));
                    ops.sync(l_fast);
                    hm.out = static_cast<float *>(dyhf_direct);
                    void * st_tmp = stream_create(dev_idx);
                    const bool wmma_used = try_hy4_head_mm_wmma_rdna(st_tmp, hm, true);
                    stream_sync(dev_idx, st_tmp);
                    stream_destroy(dev_idx, st_tmp);
                    if (!wmma_used) {
                        std::printf("    [5i-2 diag] T=%d wmma_used=0\n", T_cur);
                        head_all_ok = false;
                    }
                    hyhf_dir.resize(n_el);
                    ops.copy(l_fast, hyhf_dir.data(), dyhf_direct, n_el * sizeof(float));
                    ops.sync(l_fast);
                }

                // Now poison a separate public destination dyhf and run public ops.hy4_ext!
                ops.copy(l_fast, dyhf, poison_h.data(), n_el * sizeof(float));
                hm.out = static_cast<float *>(dyhf);
                ops.hy4_ext(l_fast, hm);
                hm.mode = 0; hm.out = static_cast<float *>(dyhr);
                ops.hy4_ext(l_rep, hm);
                ops.sync(l_fast);

                std::vector<float> hyhf(n_el), hyhr(n_el);
                ops.copy(l_fast, hyhf.data(), dyhf, n_el * sizeof(float));
                ops.copy(l_fast, hyhr.data(), dyhr, n_el * sizeof(float));
                ops.sync(l_fast);
                const Metrics mh = compare(hyhf, hyhr, n_el);
                if (mh.non_fin != 0 || mh.cos < 0.9999) {
                    std::printf("    [5i-2 diag] T=%d cos=%.6f max_abs=%.4e non_fin=%d\n",
                                T_cur, mh.cos, mh.max_abs, mh.non_fin);
                    head_all_ok = false;
                }
                if (!hyhf_dir.empty()) {
                    const Metrics md = compare(hyhf_dir, hyhr, n_el);
                    if (md.non_fin != 0 || md.cos < 0.9999) {
                        std::printf("    [5i-2 diag] direct WMMA T=%d cos=%.6f max_abs=%.4e non_fin=%d\n",
                                    T_cur, md.cos, md.max_abs, md.non_fin);
                        head_all_ok = false;
                    }
                }
                for (int t : {0, T_cur - 1}) {
                    for (int h = 0; h < H && head_all_ok; ++h) {
                        for (int r : {0, HNOUT / 2, HNOUT - 1}) {
                            dequant_q6k_row(hq6.data() + ((size_t) h * HNOUT + r) * q6_rb, HNIN, wdeq.data());
                            double ref = 0.0, l1 = 0.0;
                            for (int c = 0; c < HNIN; ++c) {
                                const double prod = (double) wdeq[c] * (double) hxh[((size_t) t * H + h) * HNIN + c];
                                ref += prod;
                                l1  += std::fabs(prod);
                            }
                            const size_t idx_o = ((size_t) t * H + h) * HNOUT + r;
                            const double got = (double) hyhf[idx_o];
                            const double tol = std::max(5e-2, 5e-4 * l1);
                            if (std::fabs(got - ref) > tol) {
                                std::printf("    [5i-2 diag] T=%d t=%d h=%d r=%d got=%.4f ref=%.4f tol=%.4f\n",
                                            T_cur, t, h, r, got, ref, tol);
                                head_all_ok = false;
                            }
                            if (!hyhf_dir.empty() && std::fabs((double) hyhf_dir[idx_o] - ref) > tol) {
                                head_all_ok = false;
                            }
                        }
                    }
                }
            }
            // P2.1: malformed head_mm (out aliases x, too-small expert_stride, or undersized weight backing) MUST throw!
            {
                void * dwh_short = ops.alloc(dev_idx, (size_t) HNOUT * q6_rb, q4_mem::device);  // only 1 head < H!
                q4a_hy4 hb{};
                hb.op = q4_hy4_head_mm; hb.T = 16; hb.H = H; hb.ldx_h = HNIN; hb.ldy_h = HNOUT;
                hb.w_g.data = static_cast<const uint8_t *>(dwh); hb.w_g.n_in = HNIN; hb.w_g.n_out = HNOUT;
                hb.w_g.row_bytes = q6_rb; hb.w_g.expert_stride = (uint64_t) HNOUT * q6_rb; hb.w_g.type = q4::T_Q6_K;
                hb.x = static_cast<const float *>(dxh); hb.mode = 1; hb.out = static_cast<float *>(dxh);
                bool alias_threw = false, stride_threw = false, short_w_threw = false;
                try { ops.hy4_ext(l_fast, hb); } catch (...) { alias_threw = true; }
                hb.out = static_cast<float *>(dyhf);
                hb.w_g.expert_stride = (uint64_t) HNOUT * q6_rb - 1u;
                try { ops.hy4_ext(l_fast, hb); } catch (...) { stride_threw = true; }
                hb.w_g.expert_stride = (uint64_t) HNOUT * q6_rb;
                hb.w_g.data = static_cast<const uint8_t *>(dwh_short);
                try { ops.hy4_ext(l_fast, hb); } catch (...) { short_w_threw = true; }
                if (!alias_threw || !stride_threw || !short_w_threw) head_all_ok = false;
                ops.release(dev_idx, dwh_short, q4_mem::device);
            }
            check(head_all_ok,
                  "P2.1/N1.5 Q6_K 128x128 head_mm at T=1,16,32 (separate direct WMMA capture + CPU ref + alias/stride/backing throws)");

            ops.release(dev_idx, dxh, q4_mem::device);
            ops.release(dev_idx, dwh, q4_mem::device);
            ops.release(dev_idx, dyhf_direct, q4_mem::device);
            ops.release(dev_idx, dyhf, q4_mem::device);
            ops.release(dev_idx, dyhr, q4_mem::device);
        }
    }

    // -------------------------------------------------------------------------
    // 5j. P0.4 + F0.1 + N1.5: Real mixed SINGLE-group ExpertPool (both hot & cold
    //     experts in ONE group) + actual 3-tensor device pointer-table readback + reset_cold!
    // -------------------------------------------------------------------------
    {
        using namespace maya::exec;
        const uint32_t NE = 8, NIN = 256, NOUT = 128;
        const size_t rb = q4::row_bytes(q4::T_Q8_0, NIN);
        const size_t t_bytes = (size_t) NE * NOUT * rb;
        std::vector<uint8_t> buf0(t_bytes, 1u), buf1(t_bytes, 2u), buf2(t_bytes, 3u);
        auto make_t = [&](const char * name, const std::vector<uint8_t> & b) {
            q4::gguf_tensor t{};
            t.name = name; t.n_dims = 3; t.ne[0] = NIN; t.ne[1] = NOUT; t.ne[2] = NE; t.ne[3] = 1;
            t.type = q4::T_Q8_0; t.data = b.data(); t.nbytes = b.size();
            return t;
        };
        const q4::gguf_tensor tg = make_t("blk.0.ffn_gate_exps.weight", buf0);
        const q4::gguf_tensor tu = make_t("blk.0.ffn_up_exps.weight", buf1);
        const q4::gguf_tensor td = make_t("blk.0.ffn_down_exps.weight", buf2);

        ExpertPool pool;
        const uint32_t g0 = pool.register_group(0, NE, {&tg, &tu, &td});
        // Single group with VRAM cap for exactly 4 of 8 experts -> genuinely mixed single group!
        const uint64_t per_exp_b = (uint64_t) NOUT * rb * 3ull;
        const uint64_t vram_cap  = per_exp_b * 4ull;
        pool.finalize(ops, dev_idx, l_fast, /*reserve_bytes=*/0, {}, vram_cap, /*ram_budget_override=*/0,
                      {}, {}, nullptr, /*disable_ram_tier=*/false);

        auto verify_single_group_3tensors = [&](uint32_t & out_hot_cnt,
                                                std::vector<uint8_t> & out_hot_mask,
                                                std::vector<const uint8_t *> out_ptrs[3]) -> bool {
            out_hot_cnt = 0u;
            out_hot_mask.assign(NE, 0u);
            for (uint32_t ti = 0; ti < 3; ++ti) {
                const q4_wdesc wv = pool.wdesc_vram_only(g0, ti);
                if (wv.experts != nullptr) {
                    out_ptrs[ti].assign(NE, nullptr);
                    ops.copy(l_fast, out_ptrs[ti].data(), wv.experts, (size_t) NE * sizeof(const uint8_t *));
                } else if (wv.data != nullptr) {
                    out_ptrs[ti].assign(NE, wv.data);
                } else {
                    out_ptrs[ti].assign(NE, nullptr);
                }
            }
            ops.sync(l_fast);
            for (uint32_t e = 0; e < NE; ++e) {
                const bool is_hot = pool.is_vram_resident(g0, e);
                if (is_hot) { ++out_hot_cnt; out_hot_mask[e] = 1u; }
                if (is_hot != pool.has_vram_pointers(g0, e)) return false;
                for (uint32_t ti = 0; ti < 3; ++ti) {
                    const uint8_t * exp_p = pool.expected_vram_only_ptr(g0, ti, e);
                    if (out_ptrs[ti][e] != exp_p) return false;
                    if ((out_ptrs[ti][e] != nullptr) != is_hot) return false;
                    if (pool.vram_only_tensor_present(g0, ti, e) != is_hot) return false;
                }
            }
            return true;
        };

        uint32_t hot_pre = 0u, hot_post = 0u, hot_reset = 0u;
        std::vector<uint8_t> mask_pre, mask_post, mask_reset;
        std::vector<const uint8_t *> ptrs_pre[3], ptrs_post[3], ptrs_reset[3];
        const bool pre_coh = verify_single_group_3tensors(hot_pre, mask_pre, ptrs_pre);
        const bool truly_mixed = (hot_pre > 0u && hot_pre < NE);
        const uint64_t gen0 = pool.residency_generation();
        // Force explicit demotion on BOTH discrete and integrated devices so every device proves
        // real identity, tier count, pointer, and generation transitions + exact reset_cold restoration!
        const uint32_t n_dem = pool.demote_cold_vram_experts(ops, l_fast, per_exp_b * 2ull);
        const uint64_t gen1 = pool.residency_generation();
        const bool post_coh = verify_single_group_3tensors(hot_post, mask_post, ptrs_post);
        bool dem_ok = (n_dem > 0u && hot_post < hot_pre && gen1 > gen0 && mask_post != mask_pre);
        for (uint32_t e = 0; e < NE && dem_ok; ++e) {
            if (mask_pre[e] && !mask_post[e]) {
                for (uint32_t ti = 0; ti < 3; ++ti) {
                    if (ptrs_pre[ti][e] == nullptr || ptrs_post[ti][e] != nullptr) dem_ok = false;
                }
            }
        }
        (void) pool.reset_cold(ops, l_fast);
        const uint64_t gen2 = pool.residency_generation();
        const bool reset_coh = verify_single_group_3tensors(hot_reset, mask_reset, ptrs_reset) &&
                               (hot_reset == hot_pre) && (mask_reset == mask_pre) && (gen2 > gen1);
        pool.release();
        check(pre_coh && truly_mixed && post_coh && dem_ok && reset_coh,
              "P0.4/F0.1/N1.5 Real mixed single-group ExpertPool: exact identities, tier counts, 3-tensor addresses & gen transitions");
    }
}

// =============================================================================
// 5l helpers: Tiny synthetic 2-layer hy_v4_flash GGUF fixture & FaultInjectingDevOps
// =============================================================================
void write_tiny_hy4_gguf(const std::string & path) {
    struct TensorDef {
        std::string name;
        std::vector<int64_t> ne;
        uint32_t type = q4::T_F32;
        std::vector<uint8_t> bytes;
    };
    auto fnv1a = [](const std::string & s) {
        uint64_t h = 1469598103934665603ull;
        for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
        return h;
    };
    auto unit_of = [](uint64_t seed, size_t i) {
        uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0x1234567ull);
        x ^= x >> 33; x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ull;
        x ^= x >> 33;
        return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
    };
    auto make_tensor = [&](const std::string & name, const std::vector<int64_t> & ne, uint32_t force_type) {
        TensorDef t;
        t.name = name; t.ne = ne; t.type = force_type;
        const uint64_t seed = fnv1a(name);
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        std::vector<float> vals((size_t) n);
        for (int64_t i = 0; i < n; ++i) {
            const double u = unit_of(seed, (size_t) i);
            if (ne.size() == 1) {
                if (name.find("norm") != std::string::npos) vals[(size_t) i] = (float) (1.0 + 0.05 * u);
                else if (name.find(".scale") != std::string::npos) vals[(size_t) i] = (float) (0.8 + 0.3 * std::fabs(u));
                else vals[(size_t) i] = (float) (0.15 * u);
            } else {
                const double in = (double) (ne[0] > 0 ? ne[0] : 1);
                vals[(size_t) i] = (float) (0.5 / std::sqrt(in) * u);
            }
        }
        if (t.type == q4::T_F32) {
            t.bytes.resize((size_t) n * 4u);
            std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
        } else if (t.type == q4::T_BF16) {
            t.bytes.resize((size_t) n * 2u);
            for (int64_t i = 0; i < n; ++i) {
                const uint16_t b = q4::fp32_to_bf16(vals[(size_t) i]);
                t.bytes[(size_t) i * 2u]      = (uint8_t) (b & 0xffu);
                t.bytes[(size_t) i * 2u + 1u] = (uint8_t) (b >> 8);
            }
        } else {
            const int64_t row_w = ne[0], nrows = n / row_w;
            const uint64_t rb = q4::row_bytes(t.type, row_w);
            t.bytes.resize((size_t) nrows * (size_t) rb);
            for (int64_t r = 0; r < nrows; ++r) {
                q4::quantize_row(t.type, vals.data() + (size_t) r * (size_t) row_w,
                                 t.bytes.data() + (size_t) r * (size_t) rb, row_w);
            }
        }
        return t;
    };

    std::vector<uint8_t> kvb;
    uint64_t kvc = 0;
    auto kv_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) kvb.push_back((uint8_t) ((v >> (8 * b)) & 0xff)); };
    auto kv_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) kvb.push_back((uint8_t) ((v >> (8 * b)) & 0xff)); };
    auto kv_f32 = [&](float f) { uint32_t v = 0; std::memcpy(&v, &f, 4); kv_u32(v); };
    auto kv_str = [&](const std::string & s) { kv_u64(s.size()); kvb.insert(kvb.end(), s.begin(), s.end()); };
    auto add_str  = [&](const std::string & k, const std::string & v) { kv_str(k); kv_u32(8); kv_str(v); ++kvc; };
    auto add_u32  = [&](const std::string & k, uint32_t v) { kv_str(k); kv_u32(4); kv_u32(v); ++kvc; };
    auto add_f32  = [&](const std::string & k, float v) { kv_str(k); kv_u32(6); kv_f32(v); ++kvc; };
    auto add_bool = [&](const std::string & k, bool v) { kv_str(k); kv_u32(7); kvb.push_back(v ? 1 : 0); ++kvc; };
    auto add_u32a = [&](const std::string & k, const std::vector<uint32_t> & a) {
        kv_str(k); kv_u32(9); kv_u32(4); kv_u64(a.size()); for (uint32_t v : a) kv_u32(v); ++kvc;
    };
    auto add_f32a = [&](const std::string & k, const std::vector<float> & a) {
        kv_str(k); kv_u32(9); kv_u32(6); kv_u64(a.size()); for (float v : a) kv_f32(v); ++kvc;
    };
    auto add_boola = [&](const std::string & k, const std::vector<uint8_t> & a) {
        kv_str(k); kv_u32(9); kv_u32(7); kv_u64(a.size()); for (uint8_t v : a) kvb.push_back(v ? 1 : 0); ++kvc;
    };

    const uint32_t NL = 2, E = 256, V = 64, NFF = 256, NE = 8, NEU = 2, FFE = 128, NLAT = 64, SFF = 128;
    const uint32_t QR = 64, KL = 64, KM = 40, VM = 32, R = 8, NOPE = KM - R, KR = KL + R;
    const uint32_t IH = 2, ID = 32, KP = 2, TOPK = 4, N_SWA = 4, HC = 2;
    const std::vector<uint32_t> heads = {8, 8};
    const std::vector<uint8_t>  swa   = {0, 1};
    const std::vector<uint8_t>  ix    = {1, 0};

    add_str("general.architecture", "hy_v4_flash");
    add_u32("hy_v4_flash.block_count", NL);
    add_u32("hy_v4_flash.context_length", 256);
    add_u32("hy_v4_flash.embedding_length", E);
    add_u32("hy_v4_flash.vocab_size", V);
    add_u32("hy_v4_flash.feed_forward_length", NFF);
    add_u32("hy_v4_flash.leading_dense_block_count", 1);
    add_u32("hy_v4_flash.expert_count", NE);
    add_u32("hy_v4_flash.expert_used_count", NEU);
    add_u32("hy_v4_flash.expert_feed_forward_length", FFE);
    add_u32("hy_v4_flash.expert_shared_count", 1);
    add_u32("hy_v4_flash.expert_latent_length", NLAT);
    add_f32("hy_v4_flash.expert_weights_scale", 2.0f);
    add_bool("hy_v4_flash.expert_weights_norm", true);
    add_u32("hy_v4_flash.expert_gating_func", 2);
    add_f32a("hy_v4_flash.swiglu_clamp_exp", {10.0f, 10.0f});
    add_f32("hy_v4_flash.attention.layer_norm_rms_epsilon", 1e-5f);
    add_u32("hy_v4_flash.attention.q_lora_rank", QR);
    add_u32("hy_v4_flash.attention.kv_lora_rank", KL);
    add_u32("hy_v4_flash.attention.key_length_mla", KM);
    add_u32("hy_v4_flash.attention.value_length_mla", VM);
    add_u32("hy_v4_flash.rope.dimension_count", R);
    add_f32("hy_v4_flash.rope.freq_base", 10000000.0f);
    add_f32("hy_v4_flash.rope.freq_base_swa", 10000.0f);
    add_u32("hy_v4_flash.attention.sliding_window", N_SWA);
    add_u32a("hy_v4_flash.attention.head_count", heads);
    add_u32("hy_v4_flash.attention.head_count_kv", 1);
    add_boola("hy_v4_flash.attention.sliding_window_pattern", swa);
    add_boola("hy_v4_flash.attention.indexer.types", ix);
    add_u32("hy_v4_flash.attention.indexer.head_count", IH);
    add_u32("hy_v4_flash.attention.indexer.key_length", ID);
    add_u32("hy_v4_flash.attention.indexer.top_k", TOPK);
    add_u32("hy_v4_flash.attention.indexer.kpool", KP);
    add_bool("hy_v4_flash.attention.indexer.kpool_select_tail", true);
    add_u32("hy_v4_flash.hyper_connection.count", HC);
    add_f32("hy_v4_flash.hyper_connection.epsilon", 1e-4f);
    add_f32("hy_v4_flash.hyper_connection.magnitude", 2.0f);

    std::vector<TensorDef> ts;
    ts.push_back(make_tensor("token_embd.weight", {E, V}, q4::T_Q8_0));
    ts.push_back(make_tensor("output.weight", {E, V}, q4::T_BF16));
    ts.push_back(make_tensor("output_norm.weight", {E}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_fn.weight", {HC * E, HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_base.weight", {HC}, q4::T_F32));
    ts.push_back(make_tensor("output_hc_scale.weight", {1}, q4::T_F32));
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const int64_t Hl = heads[il];
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_attn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_attention_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {HC * E, 2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {2 * HC}, q4::T_F32));
        ts.push_back(make_tensor(p + "hc_ffn_scale.weight", {2}, q4::T_F32));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "post_ffw_norm.weight", {E}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_a.weight", {E, QR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_q_b.weight", {QR, Hl * KM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_mqa.weight", {E, KR}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KL}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_k_b.weight", {NOPE, KL, Hl}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_v_b.weight", {KL, VM, Hl}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_gate.weight", {E, Hl * VM}, q4::T_Q8_0));
        ts.push_back(make_tensor(p + "attn_sinks.weight", {Hl}, q4::T_F32));
        ts.push_back(make_tensor(p + "attn_output.weight", {Hl * VM, E}, q4::T_Q8_0));
        if (ix[il]) {
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {E, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer.proj.weight", {E, IH}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_value.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_gate.weight", {ID, ID}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_ape.weight", {ID, KP}, q4::T_F32));
            ts.push_back(make_tensor(p + "indexer_compressor_norm.weight", {ID}, q4::T_F32));
        }
        if (il == 0) {
            ts.push_back(make_tensor(p + "ffn_gate.weight", {E, NFF}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_up.weight", {E, NFF}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_down.weight", {NFF, E}, q4::T_Q4_0));
        } else {
            ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}, q4::T_F32));
            ts.push_back(make_tensor(p + "ffn_routed_down.weight", {E, NLAT}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_routed_up.weight", {NLAT, E}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {NLAT, FFE, NE}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_up_exps.weight", {NLAT, FFE, NE}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FFE, NLAT, NE}, q4::T_Q4_0));
            ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, SFF}, q4::T_Q8_0));
            ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {SFF, E}, q4::T_Q8_0));
        }
    }

    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back((uint8_t) ((v >> (8 * b)) & 0xff)); };
    auto push_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back((uint8_t) ((v >> (8 * b)) & 0xff)); };
    auto push_str = [&](const std::string & s) { push_u64(s.size()); out.insert(out.end(), s.begin(), s.end()); };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3);
    push_u64(ts.size());
    push_u64(kvc);
    out.insert(out.end(), kvb.begin(), kvb.end());
    const uint64_t align = 32;
    uint64_t offset = 0;
    for (const auto & t : ts) {
        push_str(t.name);
        push_u32((uint32_t) t.ne.size());
        for (int64_t d : t.ne) push_u64((uint64_t) d);
        push_u32(t.type);
        push_u64(offset);
        offset += (t.bytes.size() + align - 1) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const auto & t : ts) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("failed to write synthetic hy4 gguf: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), (std::streamsize) out.size());
}

void write_tiny_dfly2_gguf(const std::string & path) {
    struct TensorDef {
        std::string name;
        std::vector<int64_t> ne;
        uint32_t type = q4::T_F32;
        std::vector<uint8_t> bytes;
    };
    auto make_tensor = [&](const std::string & name, const std::vector<int64_t> & ne) {
        TensorDef t;
        t.name = name; t.ne = ne; t.type = q4::T_F32;
        int64_t n = 1;
        for (int64_t d : ne) n *= d;
        std::vector<float> vals((size_t) n, 0.05f);
        if (ne.size() == 1 && name.find("norm") != std::string::npos) {
            std::fill(vals.begin(), vals.end(), 1.0f);
        }
        t.bytes.resize((size_t) n * sizeof(float));
        std::memcpy(t.bytes.data(), vals.data(), t.bytes.size());
        return t;
    };

    std::vector<uint8_t> kvb;
    uint64_t kvc = 0;
    auto kv_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) kvb.push_back((uint8_t) ((v >> (8 * b)) & 0xff)); };
    auto kv_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) kvb.push_back((uint8_t) ((v >> (8 * b)) & 0xff)); };
    auto kv_f32 = [&](float f) { uint32_t v = 0; std::memcpy(&v, &f, 4); kv_u32(v); };
    auto kv_str = [&](const std::string & s) { kv_u64(s.size()); kvb.insert(kvb.end(), s.begin(), s.end()); };
    auto add_str  = [&](const std::string & k, const std::string & v) { kv_str(k); kv_u32(8); kv_str(v); ++kvc; };
    auto add_u32  = [&](const std::string & k, uint32_t v) { kv_str(k); kv_u32(4); kv_u32(v); ++kvc; };
    auto add_i32  = [&](const std::string & k, int32_t v) { kv_str(k); kv_u32(5); kv_u32((uint32_t) v); ++kvc; };
    auto add_f32  = [&](const std::string & k, float v) { kv_str(k); kv_u32(6); kv_f32(v); ++kvc; };
    auto add_bool = [&](const std::string & k, bool v) { kv_str(k); kv_u32(7); kvb.push_back(v ? 1 : 0); ++kvc; };
    auto add_i32a = [&](const std::string & k, const std::vector<int32_t> & a) {
        kv_str(k); kv_u32(9); kv_u32(5); kv_u64(a.size()); for (int32_t v : a) kv_u32((uint32_t) v); ++kvc;
    };

    const uint32_t NL = 1, E = 256, V = 64, H = 8, QL = 64, KL = 64, KM = 40, VM = 32, R = 8, KR = KL + R;
    const uint32_t FF = 128, LC_INT = 64, LC_RANK = 16, SLOTS = 4;

    add_str("general.type", "drafter");
    add_str("general.architecture", "hy_v4_flash_dfly");
    add_u32("hy_v4_flash_dfly.block_count", NL);
    add_u32("hy_v4_flash_dfly.embedding_length", E);
    add_u32("hy_v4_flash_dfly.feed_forward_length", FF);
    add_u32("hy_v4_flash_dfly.attention.head_count", H);
    add_u32("hy_v4_flash_dfly.attention.q_lora_rank", QL);
    add_u32("hy_v4_flash_dfly.attention.kv_lora_rank", KL);
    add_u32("hy_v4_flash_dfly.attention.key_length_mla", KM);
    add_u32("hy_v4_flash_dfly.attention.value_length_mla", VM);
    add_u32("hy_v4_flash_dfly.block_size", 4);
    add_u32("hy_v4_flash_dfly.num_speculative_tokens", 4);
    add_i32("hy_v4_flash_dfly.mask_token_id", 2);
    add_f32("hy_v4_flash_dfly.rms_eps", 1e-5f);
    add_str("hy_v4_flash_dfly.fusion_mode", "fuse012");
    add_bool("hy_v4_flash_dfly.logit_correction", true);
    add_u32("hy_v4_flash_dfly.logit_correction_rank", LC_RANK);
    add_u32("hy_v4_flash_dfly.logit_correction_slots", SLOTS);
    add_bool("hy_v4_flash_dfly.sample_from_anchor", true);
    add_bool("hy_v4_flash_dfly.has_own_lm_head", false);
    add_bool("hy_v4_flash_dfly.confidence_head", true);
    add_bool("hy_v4_flash_dfly.confidence_head_with_lc", true);
    add_i32a("hy_v4_flash_dfly.target_kv_layers", {0});

    std::vector<TensorDef> ts;
    for (uint32_t i = 0; i < NL; ++i) {
        const std::string p = "model.dfly_layers." + std::to_string(i) + ".";
        const std::string a = p + "self_attn.";
        ts.push_back(make_tensor(p + "input_layernorm.weight", {E}));
        ts.push_back(make_tensor(p + "post_attention_layernorm.weight", {E}));
        ts.push_back(make_tensor(a + "post_proj_norm.weight", {E}));
        ts.push_back(make_tensor(a + "q_a_layernorm.weight", {QL}));
        ts.push_back(make_tensor(a + "kv_a_layernorm.weight", {KL}));
        ts.push_back(make_tensor(a + "learnable_sink_param", {H}));
        ts.push_back(make_tensor(a + "q_a_proj.weight", {E, QL}));
        ts.push_back(make_tensor(a + "q_b_proj.weight", {QL, H * KM}));
        ts.push_back(make_tensor(a + "kv_a_proj_with_mqa.weight", {E, KR}));
        ts.push_back(make_tensor(a + "kv_b_proj.weight", {KL, H * (KM - R + VM)}));
        ts.push_back(make_tensor(a + "linear_gate.weight", {E, H * VM}));
        ts.push_back(make_tensor(a + "o_proj.weight", {H * VM, E}));
        ts.push_back(make_tensor(p + "mlp.gate_proj.weight", {E, FF}));
        ts.push_back(make_tensor(p + "mlp.up_proj.weight", {E, FF}));
        ts.push_back(make_tensor(p + "mlp.down_proj.weight", {FF, E}));
    }
    const std::string top = "model.dfly_layers.";
    ts.push_back(make_tensor(top + "final_norm.weight", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.eh_proj.weight", {2 * E, E}));
    ts.push_back(make_tensor(top + "mtp_fusion.enorm.weight", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.hnorm.weight", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.gate", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.gate1", {E}));
    ts.push_back(make_tensor(top + "mtp_fusion.gate2", {E}));
    ts.push_back(make_tensor(top + "logit_correction.hidden_norm.weight", {E}));
    ts.push_back(make_tensor(top + "logit_correction.embed_norm.weight", {E}));
    ts.push_back(make_tensor(top + "logit_correction.gate_proj.weight", {2 * E, LC_INT}));
    ts.push_back(make_tensor(top + "logit_correction.up_proj.weight", {2 * E, LC_INT}));
    ts.push_back(make_tensor(top + "logit_correction.down_proj.weight", {LC_INT, LC_RANK}));
    ts.push_back(make_tensor(top + "logit_correction.out_proj.weight", {LC_RANK, V}));
    ts.push_back(make_tensor(top + "logit_correction.slot_scale", {SLOTS}));
    ts.push_back(make_tensor(top + "confidence_head.proj.weight", {E + LC_RANK, 1}));
    ts.push_back(make_tensor(top + "confidence_head.proj.bias", {1}));

    std::vector<uint8_t> out;
    auto push_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back((uint8_t) ((v >> (8 * b)) & 0xff)); };
    auto push_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back((uint8_t) ((v >> (8 * b)) & 0xff)); };
    auto push_str = [&](const std::string & s) { push_u64(s.size()); out.insert(out.end(), s.begin(), s.end()); };
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    push_u32(3);
    push_u64(ts.size());
    push_u64(kvc);
    out.insert(out.end(), kvb.begin(), kvb.end());
    const uint64_t align = 32;
    uint64_t offset = 0;
    for (const auto & t : ts) {
        push_str(t.name);
        push_u32((uint32_t) t.ne.size());
        for (int64_t d : t.ne) push_u64((uint64_t) d);
        push_u32(t.type);
        push_u64(offset);
        offset += (t.bytes.size() + align - 1) / align * align;
    }
    while (out.size() % align) out.push_back(0);
    for (const auto & t : ts) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % align) out.push_back(0);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("failed to write synthetic dfly2 gguf: " + path);
    f.write(reinterpret_cast<const char *>(out.data()), (std::streamsize) out.size());
}

// Transparent q4_dev_ops delegator with deterministic fault-injection hooks & submission counter for P0.4/R0.1/F0.1/P1.9 tests.
class FaultInjectingDevOps final : public q4_dev_ops {
public:
    explicit FaultInjectingDevOps(q4_dev_ops & base) : base_(base) {}
    ~FaultInjectingDevOps() override {
        fail_adopt_deferred = false;
        fail_next_sync_dev  = -1;
        fail_sync_remaining = 0;
        (void) retry_retained_releases();
    }
    int    force_discrete_dev                  = -1;
    int    fail_next_sync_dev                  = -1;
    int    fail_sync_remaining                 = 0;   // if >0, fails next N syncs on fail_next_sync_dev (0 = single shot when >=0)
    int    fail_copy_queue                     = -1;
    int    fail_copy_countdown                 = -1;
    size_t fail_copy_match_bytes               = 0u;  // if >0, only counts copies whose byte size equals this value
    int    arm_sync_fail_on_fill_dev           = -1;
    int    arm_sync_fail_target_dev            = -1;
    int    fail_copy_peer_countdown            = -1;
    int    fail_copy_peer_after_submit_countdown = -1;
    int    event_record_fail_countdown         = -1;
    int    event_wait_fail_countdown           = -1;
    bool   fail_adopt_deferred                 = false;
    bool   inject_freed_with_wait_err          = false;
    int    fail_copy_remaining                 = 0;
    int    swap_readback_dev                   = -1;
    size_t swap_readback_bytes                 = 0u;
    bool   swap_readback_triggered             = false;
    std::atomic<uint64_t> submissions{0};
    std::atomic<uint64_t> sync_attempts_by_dev[8]{};
    std::atomic<uint64_t> sync_successes_by_dev[8]{};
    std::atomic<uint64_t> sync_attempts_by_queue[2]{};
    std::atomic<uint64_t> sync_successes_by_queue[2]{};

    void note_sub() noexcept { submissions.fetch_add(1u, std::memory_order_relaxed); }
    void reset_sync_counts() noexcept {
        for (auto & a : sync_attempts_by_dev) a.store(0u, std::memory_order_relaxed);
        for (auto & a : sync_successes_by_dev) a.store(0u, std::memory_order_relaxed);
        for (auto & a : sync_attempts_by_queue) a.store(0u, std::memory_order_relaxed);
        for (auto & a : sync_successes_by_queue) a.store(0u, std::memory_order_relaxed);
    }

    const maya_backend_ops_v1 * table() const override { return base_.table(); }
    std::string fast_entries(int d) const override { return base_.fast_entries(d); }
    void fb(const q4_launch & l, const q4a_fb & a) override { note_sub(); base_.fb(l, a); }
    void reserve_fast(int d, uint64_t n) override { note_sub(); base_.reserve_fast(d, n); }
    void reserve_fitq(int d, uint64_t n) override { note_sub(); base_.reserve_fitq(d, n); }
    void reserve_tc(int d, const q4_tc_budget & b) override { note_sub(); base_.reserve_tc(d, b); }
    void set_bp4_head(int d, const uint8_t * p, int32_t n, float s, void * x) override { base_.set_bp4_head(d, p, n, s, x); }
    uint64_t kernels2_launches() const override { return base_.kernels2_launches(); }
    void mm_multi(const q4_launch & l, const q4a_mm * a, int n) override { note_sub(); base_.mm_multi(l, a, n); }
    void hc_combine_norm(const q4_launch & l, const q4a_hc_combine & c, const q4a_norm & n) override { note_sub(); base_.hc_combine_norm(l, c, n); }
    bool shexp_gu_swiglu(const q4_launch & l, const q4a_mm & g, const q4a_mm & u, float * o) override { note_sub(); return base_.shexp_gu_swiglu(l, g, u, o); }
    bool shexp_down_swiglu(const q4_launch & l, const q4a_mm & d, const float * g, int32_t n) override { note_sub(); return base_.shexp_down_swiglu(l, d, g, n); }
    bool shexp_pf_fused(const q4_launch & l, const q4a_mm & g, const q4a_mm & u, const q4a_mm & d) override { note_sub(); return base_.shexp_pf_fused(l, g, u, d); }
    bool gdn_step_t1(const q4_launch & l, const q4a_gdn & a) override { note_sub(); return base_.gdn_step_t1(l, a); }
    bool gdn_conv_prep(const q4_launch & l, const q4a_gdn & a) override { note_sub(); return base_.gdn_conv_prep(l, a); }
    bool gdn_pf_compact_ok(const q4_launch & l, const q4a_gdn & a) override { return base_.gdn_pf_compact_ok(l, a); }
    bool gdn_out_rot_mm(const q4_launch & l, const q4a_gdn & a, const q4a_mm & m) override { note_sub(); return base_.gdn_out_rot_mm(l, a, m); }
    bool embed_raw_supported(uint32_t t) const override { return base_.embed_raw_supported(t); }
    bool embed_raw(const q4_launch & l, const uint8_t * p, uint32_t t, uint64_t rb, int32_t i, int32_t o, int32_t r, float * y) override {
        note_sub();
        return base_.embed_raw(l, p, t, rb, i, o, r, y);
    }
    bool moe_pf_up(const q4_launch & l, const q4a_moe & a) override { note_sub(); return base_.moe_pf_up(l, a); }
    bool moe_pf_up_bf16(const q4_launch & l, const q4a_moe & a) override { note_sub(); return base_.moe_pf_up_bf16(l, a); }
    bool moe_pf_down_bf16(const q4_launch & l, const q4a_moe & a, bool b, const q4a_fb & c) override { note_sub(); return base_.moe_pf_down_bf16(l, a, b, c); }
    bool hc_dec_fused_ok(const q4_launch & l) override { return base_.hc_dec_fused_ok(l); }
    bool hc_norm_down_inj(const q4_launch & l, const q4a_norm & n, const q4a_mm & d, const q4a_mm & i, float * r) override {
        note_sub();
        return base_.hc_norm_down_inj(l, n, d, i, r);
    }
    bool hc_up_mix_recomp(const q4_launch & l, const q4a_hc_mix & m, const float * r, const float * nw, int32_t wg, const float * rs) override {
        note_sub();
        return base_.hc_up_mix_recomp(l, m, r, nw, wg, rs);
    }
    bool fitq_moe_down_hc(const q4_launch & l, const q4a_moe & a, const float * inj) override { note_sub(); return base_.fitq_moe_down_hc(l, a, inj); }
    bool fitq_moe_down_hc_norm(const q4_launch & l, const q4a_moe & a, const q4a_hc_combine & c, const q4a_norm & n) override {
        note_sub();
        return base_.fitq_moe_down_hc_norm(l, a, c, n);
    }
    bool fitq_moe_down_split(const q4_launch & l, const q4a_moe & a, int ph) override { note_sub(); return base_.fitq_moe_down_split(l, a, ph); }
    bool window_commit(const q4_launch & l, const q4a_win_commit & a) override { note_sub(); return base_.window_commit(l, a); }
    void norm_rope_ext(const q4_launch & l, const maya_norm_rope_desc & a) override { note_sub(); base_.norm_rope_ext(l, a); }
    void epilogue_ext(const q4_launch & l, const maya_epilogue_desc & a) override { note_sub(); base_.epilogue_ext(l, a); }
    void kda_ext(const q4_launch & l, const maya_kda_desc & a) override { note_sub(); base_.kda_ext(l, a); }
    void mla_ext(const q4_launch & l, const maya_mla_desc & a) override { note_sub(); base_.mla_ext(l, a); }
    void msa_ext(const q4_launch & l, const maya_msa_desc & a) override { note_sub(); base_.msa_ext(l, a); }
    void swa_ext(const q4_launch & l, const maya_swa_desc & a) override { note_sub(); base_.swa_ext(l, a); }
    void hc_stream_ext(const q4_launch & l, const maya_hc_stream_desc & a) override { note_sub(); base_.hc_stream_ext(l, a); }
    void kv_step_ext(const q4_launch & l, const maya_kv_step_desc & a) override { note_sub(); base_.kv_step_ext(l, a); }
    void ik2_ext(const q4_launch & l, const q4a_ik2 & a) override { note_sub(); base_.ik2_ext(l, a); }
    void nc_ext(const q4_launch & l, const q4a_nc & a) override { note_sub(); base_.nc_ext(l, a); }
    void glm53_ext(const q4_launch & l, const q4a_glm53 & a) override { note_sub(); base_.glm53_ext(l, a); }
    void ds4_ext(const q4_launch & l, const q4a_ds4 & a) override { note_sub(); base_.ds4_ext(l, a); }
    void hy4_ext(const q4_launch & l, const q4a_hy4 & a) override { note_sub(); base_.hy4_ext(l, a); }
    uint64_t fitq_scratch_generation(int d) const override { return base_.fitq_scratch_generation(d); }
    uint64_t graph_scratch_generation(int d) const override { return base_.graph_scratch_generation(d); }
    int n_devices() const override { return base_.n_devices(); }
    q4_dev_info info(int d) const override {
        q4_dev_info di = base_.info(d);
        if (d == force_discrete_dev) di.integrated = false;
        return di;
    }
    void * alloc(int d, size_t n, q4_mem k) override {
        note_sub();
        void * p = base_.alloc(d, n, k);
        if (k == q4_mem::device && p != nullptr) dev_ptrs_.insert(p);
        return p;
    }
    void release(int d, void * p, q4_mem k) override {
        if (k == q4_mem::device && p != nullptr) dev_ptrs_.erase(p);
        base_.release(d, p, k);
        if (inject_freed_with_wait_err && p != nullptr) {
            throw q4::error("FaultInjectingDevOps: injected post-free queue wait error");
        }
    }
    q4_release_outcome release_checked(int d, void * p, q4_mem k, std::string * err_out = nullptr) noexcept override {
        if (k == q4_mem::device && p != nullptr) dev_ptrs_.erase(p);
        q4_release_outcome r = base_.release_checked(d, p, k, err_out);
        if (inject_freed_with_wait_err && p != nullptr && r.freed) {
            r.had_error = true;
            if (err_out != nullptr && err_out->empty()) {
                try { *err_out = "FaultInjectingDevOps: injected post-free queue wait error"; } catch (...) {}
            }
        }
        return r;
    }
    bool adopt_deferred_release(int d, void * p, q4_mem k,
                                maya_reclaim_cb_v1 on_reclaimed, void * user) noexcept override {
        if (fail_adopt_deferred) return false;
        return base_.adopt_deferred_release(d, p, k, on_reclaimed, user);
    }
    void * mapped_host_base(void * p) const override { return base_.mapped_host_base(p); }
    void * device_ptr(void * p) const override { return base_.device_ptr(p); }
    void copy(const q4_launch & l, void * dst, const void * src, size_t n) override {
        note_sub();
        if (fail_copy_countdown >= 0 && (fail_copy_queue < 0 || l.queue == fail_copy_queue) &&
            (fail_copy_match_bytes == 0u || n == fail_copy_match_bytes)) {
            if (fail_copy_countdown == 0) {
                if (fail_copy_remaining > 1) {
                    --fail_copy_remaining;
                } else {
                    fail_copy_remaining   = 0;
                    fail_copy_countdown   = -1;
                    fail_copy_match_bytes = 0u;
                }
                throw q4::error("FaultInjectingDevOps: injected copy failure");
            }
            --fail_copy_countdown;
        }
        base_.copy(l, dst, src, n);
        // Deterministic XOR-preserving address swap on D2H pointer-table readback ONLY
        // (src is a tracked device allocation, dst is host memory): swaps two distinct
        // non-null pointers in dst so presence XOR (1^0=1) still passes while exact
        // expert-address verification catches the mismatch!
        if (swap_readback_dev == l.dev && swap_readback_bytes > 0u && n == swap_readback_bytes &&
            !swap_readback_triggered &&
            dev_ptrs_.count(const_cast<void *>(src)) > 0u && dev_ptrs_.count(dst) == 0u) {
            base_.sync(l);
            auto ** ptrs = static_cast<const uint8_t **>(dst);
            const size_t cnt = n / sizeof(const uint8_t *);
            size_t first = cnt, second = cnt;
            for (size_t i = 0; i < cnt; ++i) {
                if (ptrs[i] != nullptr) {
                    if (first == cnt) first = i;
                    else if (ptrs[i] != ptrs[first]) { second = i; break; }
                }
            }
            if (first < cnt && second < cnt) {
                std::swap(ptrs[first], ptrs[second]);
                swap_readback_triggered = true;
            }
        }
    }
    void copy_peer(int dd, void * dst, int sd, const void * src, size_t n) override {
        note_sub();
        if (fail_copy_peer_countdown >= 0) {
            if (fail_copy_peer_countdown == 0) {
                fail_copy_peer_countdown = -1;
                throw q4::error("FaultInjectingDevOps: injected copy_peer failure");
            }
            --fail_copy_peer_countdown;
        }
        base_.copy_peer(dd, dst, sd, src, n);
        if (fail_copy_peer_after_submit_countdown >= 0) {
            if (fail_copy_peer_after_submit_countdown == 0) {
                fail_copy_peer_after_submit_countdown = -1;
                throw q4::error("FaultInjectingDevOps: injected post-submission copy_peer completion-event failure");
            }
            --fail_copy_peer_after_submit_countdown;
        }
    }
    void fill(const q4_launch & l, void * dst, int b, size_t n) override {
        note_sub();
        base_.fill(l, dst, b, n);
        if (arm_sync_fail_on_fill_dev == l.dev && arm_sync_fail_target_dev >= 0) {
            fail_next_sync_dev        = arm_sync_fail_target_dev;
            arm_sync_fail_on_fill_dev = -1;
            arm_sync_fail_target_dev  = -1;
        }
    }
    int event_record(const q4_launch & l) override {
        note_sub();
        if (event_record_fail_countdown >= 0) {
            if (event_record_fail_countdown == 0) {
                event_record_fail_countdown = -1;
                throw q4::error("FaultInjectingDevOps: injected event_record failure");
            }
            --event_record_fail_countdown;
        }
        return base_.event_record(l);
    }
    void event_wait(const q4_launch & l, int ev) override {
        note_sub();
        if (event_wait_fail_countdown >= 0) {
            if (event_wait_fail_countdown == 0) {
                event_wait_fail_countdown = -1;
                throw q4::error("FaultInjectingDevOps: injected event_wait failure");
            }
            --event_wait_fail_countdown;
        }
        base_.event_wait(l, ev);
    }
    bool event_done(int ev) override { return base_.event_done(ev); }
    void event_free(int ev) override { base_.event_free(ev); }
    void sync(const q4_launch & l) override {
        note_sub();
        if (l.dev >= 0 && l.dev < 8) sync_attempts_by_dev[l.dev].fetch_add(1u, std::memory_order_relaxed);
        if (l.queue >= 0 && l.queue < 2) sync_attempts_by_queue[l.queue].fetch_add(1u, std::memory_order_relaxed);
        if (fail_next_sync_dev == l.dev) {
            if (fail_sync_remaining > 1) {
                --fail_sync_remaining;
            } else {
                fail_sync_remaining = 0;
                fail_next_sync_dev  = -1;
            }
            throw q4::error("FaultInjectingDevOps: injected sync failure");
        }
        base_.sync(l);
        if (l.dev >= 0 && l.dev < 8) sync_successes_by_dev[l.dev].fetch_add(1u, std::memory_order_relaxed);
        if (l.queue >= 0 && l.queue < 2) sync_successes_by_queue[l.queue].fetch_add(1u, std::memory_order_relaxed);
    }
    void graph_begin(const q4_launch & l) override { note_sub(); base_.graph_begin(l); }
    int graph_end(const q4_launch & l) override { note_sub(); return base_.graph_end(l); }
    void graph_launch(const q4_launch & l, int g) override { note_sub(); base_.graph_launch(l, g); }
    void graph_free(int g) override { base_.graph_free(g); }
    void mm(const q4_launch & l, const q4a_mm & a) override { note_sub(); base_.mm(l, a); }
    void quant_q8(const q4_launch & l, const q4a_mm & a) override { note_sub(); base_.quant_q8(l, a); }
    void norm(const q4_launch & l, const q4a_norm & a) override { note_sub(); base_.norm(l, a); }
    void rope(const q4_launch & l, const q4a_rope & a) override { note_sub(); base_.rope(l, a); }
    void elem(const q4_launch & l, const q4a_elem & a) override { note_sub(); base_.elem(l, a); }
    void steer(const q4_launch & l, const q4a_steer & a) override { note_sub(); base_.steer(l, a); }
    void hc_up_mix(const q4_launch & l, const q4a_hc & a) override { note_sub(); base_.hc_up_mix(l, a); }
    void hc_combine(const q4_launch & l, const q4a_hc & a) override { note_sub(); base_.hc_combine(l, a); }
    void router(const q4_launch & l, const q4a_router & a) override { note_sub(); base_.router(l, a); }
    void moe_count(const q4_launch & l, const q4a_moe & a) override { note_sub(); base_.moe_count(l, a); }
    void moe_scan(const q4_launch & l, const q4a_moe & a) override { note_sub(); base_.moe_scan(l, a); }
    void moe_fill(const q4_launch & l, const q4a_moe & a) override { note_sub(); base_.moe_fill(l, a); }
    void moe_up(const q4_launch & l, const q4a_moe & a) override { note_sub(); base_.moe_up(l, a); }
    void moe_down(const q4_launch & l, const q4a_moe & a) override { note_sub(); base_.moe_down(l, a); }
    void attn_prep(const q4_launch & l, const q4a_attn_prep & a) override { note_sub(); base_.attn_prep(l, a); }
    void qsa_pool(const q4_launch & l, const q4a_qsa & a) override { note_sub(); base_.qsa_pool(l, a); }
    void qsa_score(const q4_launch & l, const q4a_qsa & a) override { note_sub(); base_.qsa_score(l, a); }
    void qsa_topk(const q4_launch & l, const q4a_qsa & a) override { note_sub(); base_.qsa_topk(l, a); }
    void attn(const q4_launch & l, const q4a_attn & a) override { note_sub(); base_.attn(l, a); }
    void attn_merge(const q4_launch & l, const q4a_attn & a) override { note_sub(); base_.attn_merge(l, a); }
    void gdn_conv(const q4_launch & l, const q4a_gdn & a) override { note_sub(); base_.gdn_conv(l, a); }
    void gdn_prep(const q4_launch & l, const q4a_gdn & a) override { note_sub(); base_.gdn_prep(l, a); }
    void gdn_scan(const q4_launch & l, const q4a_gdn & a) override { note_sub(); base_.gdn_scan(l, a); }
    void gdn_wy(const q4_launch & l, const q4a_gdn & a) override { note_sub(); base_.gdn_wy(l, a); }
    void gdn_out(const q4_launch & l, const q4a_gdn & a) override { note_sub(); base_.gdn_out(l, a); }
    void ple_gate(const q4_launch & l, const q4a_ple & a) override { note_sub(); base_.ple_gate(l, a); }
    void ple_conv(const q4_launch & l, const q4a_ple & a) override { note_sub(); base_.ple_conv(l, a); }
    void embed(const q4_launch & l, const q4a_head & a) override { note_sub(); base_.embed(l, a); }
    void mtp_in(const q4_launch & l, const q4a_head & a) override { note_sub(); base_.mtp_in(l, a); }
    void draft_pick(const q4_launch & l, const q4a_head & a) override { note_sub(); base_.draft_pick(l, a); }
    bool argmax_rows(const q4_launch & l, const float * x, int32_t nr, int32_t nv, void * sc, int32_t * o) override {
        note_sub();
        return base_.argmax_rows(l, x, nr, nv, sc, o);
    }
    bool top_rows(const q4_launch & l, const float * x, int32_t nr, int32_t nv, int32_t k, void * sc, void * o) override {
        note_sub();
        return base_.top_rows(l, x, nr, nv, k, sc, o);
    }
    bool topp_sample(const q4_launch & l, const q4a_topp & a) override { note_sub(); return base_.topp_sample(l, a); }
    void decode_rows(const q4_launch & l, const q4a_mm & a) override { note_sub(); base_.decode_rows(l, a); }
    void selftest(const q4_launch & l, const q4a_selftest & a) override { note_sub(); base_.selftest(l, a); }

private:
    q4_dev_ops & base_;
    std::unordered_set<void *> dev_ptrs_;
};

// -----------------------------------------------------------------------------
// 5k. G0.1: Single mixed group with VRAM + RAM + Disk experts (2 VRAM, 2 RAM, 36 Disk,
//     32-slot Disk ring): Disk-only selection, simultaneous VRAM+RAM+Disk selection,
//     ring eviction clearing previous owner in d_gpu_visible_ptr_table, wdesc_vram_only
//     still excluding Disk, and reset_cold clearing Disk ring owners.
//     Uses FaultInjectingDevOps(force_discrete_dev=dev_idx) so the exact discrete
//     CPU-RAM + GPU-VRAM + GPU-Disk mixed-lane contract runs on BOTH APU and discrete GPUs.
// -----------------------------------------------------------------------------
void run_g01_mixed_vram_ram_disk_test(q4_dev_ops & base_ops, int dev_idx) {
    using namespace maya::exec;
    FaultInjectingDevOps ops(base_ops);
    ops.force_discrete_dev = dev_idx;
    q4_launch l_fast{dev_idx, q4_queue_compute, {}};
    l_fast.mode.fast        = true;
    l_fast.mode.prompt_fast = true;

    const uint32_t NE = 64, NIN = 128, NOUT = 64;
    const size_t rb_in  = q4::row_bytes(q4::T_Q8_0, NIN);
    const size_t rb_out = q4::row_bytes(q4::T_Q8_0, NOUT);
    const size_t g_bytes = (size_t) NE * NOUT * rb_in;
    const size_t u_bytes = (size_t) NE * NOUT * rb_in;
    const size_t d_bytes = (size_t) NE * NIN * rb_out;

    Rng rng(0x6010aabbull + (uint64_t) dev_idx);
    std::vector<uint8_t> wg(g_bytes, 0u), wu(u_bytes, 0u), wd(d_bytes, 0u);
    for (uint32_t e = 0; e < NE; ++e) {
        const float esc = 0.2f + 0.02f * (float) e;
        std::vector<float> row_in(NIN), row_out(NOUT);
        for (uint32_t r = 0; r < NOUT; ++r) {
            for (uint32_t c = 0; c < NIN; ++c) row_in[c] = esc * rng.uniform(-0.4f, 0.4f);
            quantize_q8_0_row(row_in.data(), (int) NIN, wg.data() + ((size_t) e * NOUT + r) * rb_in);
            for (uint32_t c = 0; c < NIN; ++c) row_in[c] = esc * rng.uniform(-0.4f, 0.4f);
            quantize_q8_0_row(row_in.data(), (int) NIN, wu.data() + ((size_t) e * NOUT + r) * rb_in);
        }
        for (uint32_t r = 0; r < NIN; ++r) {
            for (uint32_t c = 0; c < NOUT; ++c) row_out[c] = esc * rng.uniform(-0.4f, 0.4f);
            quantize_q8_0_row(row_out.data(), (int) NOUT, wd.data() + ((size_t) e * NIN + r) * rb_out);
        }
    }
    auto make_t = [&](const char * name, uint32_t n0, uint32_t n1, const std::vector<uint8_t> & b) {
        q4::gguf_tensor t{};
        t.name = name; t.n_dims = 3; t.ne[0] = n0; t.ne[1] = n1; t.ne[2] = NE; t.ne[3] = 1;
        t.type = q4::T_Q8_0; t.data = b.data(); t.nbytes = b.size();
        return t;
    };
    const q4::gguf_tensor tg = make_t("blk.0.ffn_gate_exps.weight", NIN, NOUT, wg);
    const q4::gguf_tensor tu = make_t("blk.0.ffn_up_exps.weight", NIN, NOUT, wu);
    const q4::gguf_tensor td = make_t("blk.0.ffn_down_exps.weight", NOUT, NIN, wd);

    ExpertPool pool;
    const uint32_t g0 = pool.register_group(0, NE, {&tg, &tu, &td});
    const uint64_t per_exp_b = (uint64_t) NOUT * rb_in * 2ull + (uint64_t) NIN * rb_out;
    // Budget 24 experts of VRAM: compute_ring_plan reserves B/8 = 3 ring slots for disk staging,
    // leaving 21 VRAM-resident experts [0..20], 2 RAM-resident experts [21..22], and 41 Disk experts [23..63].
    pool.finalize(ops, dev_idx, l_fast, /*reserve_bytes=*/0, {}, per_exp_b * 24ull, per_exp_b * 2ull,
                  {}, {}, nullptr, /*disable_ram_tier=*/false);

    const bool tiers_ok =
        pool.is_vram_resident(g0, 0)  && pool.is_vram_resident(g0, 20) &&
        pool.is_ram_resident(g0, 21)  && pool.is_ram_resident(g0, 22)  &&
        !pool.is_vram_resident(g0, 23) && !pool.is_ram_resident(g0, 23) &&
        pool.has_ram_experts(g0) && pool.has_disk_experts_any();

    std::vector<float> hx(NIN);
    for (uint32_t c = 0; c < NIN; ++c) hx[c] = rng.uniform(-0.7f, 0.7f);
    auto deq_q8_dot = [](const uint8_t * row, const float * x, uint32_t n) -> float {
        double s = 0.0;
        for (uint32_t b = 0; b < n / 32u; ++b) {
            const uint8_t * blk = row + (size_t) b * 34u;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            for (uint32_t i = 0; i < 32u; ++i) {
                s += (double) (d * (float) (int8_t) blk[2 + i]) * (double) x[b * 32u + i];
            }
        }
        return (float) s;
    };
    auto cpu_expert_out = [&](uint32_t e) {
        std::vector<float> act(NOUT), out(NIN);
        for (uint32_t r = 0; r < NOUT; ++r) {
            const float gv = deq_q8_dot(wg.data() + ((size_t) e * NOUT + r) * rb_in, hx.data(), NIN);
            const float uv = deq_q8_dot(wu.data() + ((size_t) e * NOUT + r) * rb_in, hx.data(), NIN);
            act[r] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
        for (uint32_t r = 0; r < NIN; ++r) {
            out[r] = deq_q8_dot(wd.data() + ((size_t) e * NIN + r) * rb_out, act.data(), NOUT);
        }
        return out;
    };

    void * dx    = ops.alloc(dev_idx, NIN * sizeof(float), q4_mem::device);
    void * dsel  = ops.alloc(dev_idx, 4u * sizeof(int32_t), q4_mem::device);
    void * dwts  = ops.alloc(dev_idx, 4u * sizeof(float), q4_mem::device);
    void * dact  = ops.alloc(dev_idx, 4u * NOUT * sizeof(float), q4_mem::device);
    void * dlan  = ops.alloc(dev_idx, 4u * NIN * sizeof(float), q4_mem::device);
    void * dsh   = ops.alloc(dev_idx, NIN * sizeof(float), q4_mem::device);
    void * dout  = ops.alloc(dev_idx, NIN * sizeof(float), q4_mem::device);
    ops.copy(l_fast, dx, hx.data(), NIN * sizeof(float));
    ops.fill(l_fast, dsh, 0, NIN * sizeof(float));

    CpuRamExpertLane lane(2);
    auto run_mixed_eval = [&](const std::vector<int32_t> & sel, const std::vector<float> & wts) {
        pool.prepare_disk_experts(ops, l_fast, g0, sel.data(), sel.size());
        ops.copy(l_fast, dsel, sel.data(), sel.size() * sizeof(int32_t));
        ops.copy(l_fast, dwts, wts.data(), wts.size() * sizeof(float));
        ops.fill(l_fast, dout, 0, NIN * sizeof(float));

        HybridMoEArgs hma{};
        hma.group           = g0;
        hma.gate_idx        = 0;
        hma.up_idx          = 1;
        hma.down_idx        = 2;
        hma.merged_gu       = false;
        hma.act             = MoEActKind::SwiGLU;
        hma.T               = 1;
        hma.E               = (int32_t) NIN;
        hma.NFF             = (int32_t) NOUT;
        hma.k_used          = (int32_t) sel.size();
        hma.d_x             = static_cast<const float *>(dx);
        hma.h_sel           = sel.data();
        hma.h_wts           = wts.data();
        hma.d_out           = static_cast<float *>(dout);
        hma.allow_rebalance = false;
        hma.gpu_vram_inits_out = true;
        hma.gpu_vram_batch_fn = [&](int32_t * d_sel_use) {
            int32_t * use_sel = d_sel_use ? d_sel_use : static_cast<int32_t *>(dsel);
            ops.fill(l_fast, dact, 0, sel.size() * NOUT * sizeof(float));
            ops.fill(l_fast, dlan, 0, sel.size() * NIN * sizeof(float));
            q4a_hy4 gu{};
            gu.op = q4_hy4_moe_gu_clamp; gu.T = 1; gu.n_expert = (int32_t) NE;
            gu.top_k = (int32_t) sel.size(); gu.mode = 0;
            gu.x = static_cast<const float *>(dx); gu.sel_idx = use_sel;
            gu.out = static_cast<float *>(dact);
            gu.w_g = pool.wdesc_gpu_visible(g0, 0);
            gu.w_u = pool.wdesc_gpu_visible(g0, 1);
            ops.hy4_ext(l_fast, gu);

            q4a_moe md{};
            md.gate = pool.wdesc_gpu_visible(g0, 0);
            md.up   = pool.wdesc_gpu_visible(g0, 1);
            md.down = pool.wdesc_gpu_visible(g0, 2);
            md.cur  = static_cast<const float *>(dx); md.ldx = (int32_t) NIN;
            md.T = 1; md.k0 = (int32_t) sel.size(); md.k_il = (int32_t) sel.size();
            md.n_expert = (int32_t) NE; md.n_ff = (int32_t) NOUT; md.n_embd = (int32_t) NIN;
            md.sel = use_sel; md.lsel = (int32_t) sel.size();
            md.wts = static_cast<const float *>(dwts); md.lwt = (int32_t) sel.size();
            md.act = static_cast<float *>(dact); md.lda = (int32_t) NOUT;
            md.lane = static_cast<float *>(dlan); md.ldlane = (int32_t) NIN;
            md.sh = static_cast<const float *>(dsh); md.ldh = (int32_t) NIN;
            md.out = static_cast<float *>(dout); md.ldo = (int32_t) NIN;
            ops.moe_down(l_fast, md);
        };
        lane.execute(ops, l_fast, pool, hma);
        ops.sync(l_fast);
        std::vector<float> got(NIN, 0.0f);
        ops.copy(l_fast, got.data(), dout, NIN * sizeof(float));
        ops.sync(l_fast);
        return got;
    };

    auto read_gpu_vis_tbl0 = [&]() {
        std::vector<const uint8_t *> tbl(NE, nullptr);
        const q4_wdesc wgv = pool.wdesc_gpu_visible(g0, 0);
        if (wgv.experts != nullptr) {
            ops.copy(l_fast, tbl.data(), wgv.experts, (size_t) NE * sizeof(const uint8_t *));
            ops.sync(l_fast);
        }
        return tbl;
    };

    // R0.1: Interrupted disk staging on EMPTY slots across tensors 0, 1, 2 MUST throw without
    // leaving a partial half-staged expert or corrupting the pool; immediate retry MUST succeed with 1x parity!
    bool r01_empty_retry_ok = true;
    for (int fail_ti = 0; fail_ti < 3; ++fail_ti) {
        const int32_t ex = 23 + fail_ti;  // experts 23, 24, 25 into unused empty ring slots 0, 1, 2
        ops.fail_copy_queue     = q4_queue_copy;
        ops.fail_copy_countdown = fail_ti;
        bool threw_t = false;
        try {
            pool.prepare_disk_experts(ops, l_fast, g0, &ex, 1u);
        } catch (...) {
            threw_t = true;
        }
        ops.fail_copy_queue     = -1;
        ops.fail_copy_countdown = -1;
        const auto tbl_after_fail = read_gpu_vis_tbl0();
        if (!threw_t || pool.is_corrupted() || tbl_after_fail[(size_t) ex] != nullptr ||
            pool.expected_gpu_visible_ptr(g0, 0, (uint32_t) ex) != nullptr) {
            r01_empty_retry_ok = false;
        }
        // Retry the exact same selection -> MUST stage all 3 tensors + table and match exact 1x CPU parity!
        const std::vector<float> ref_ex = cpu_expert_out((uint32_t) ex);
        const std::vector<float> got_ex = run_mixed_eval({ex}, {1.0f});
        const Metrics mex = compare(got_ex, ref_ex, (size_t) NIN);
        if (mex.non_fin != 0 || mex.max_abs >= 2e-2 || mex.rel_l2 >= 1e-2) {
            r01_empty_retry_ok = false;
        }
    }

    const std::vector<float> ref23 = cpu_expert_out(23);
    const std::vector<float> got_d23 = run_mixed_eval({23}, {1.0f});
    const Metrics md23 = compare(got_d23, ref23, (size_t) NIN);
    const auto tbl_after_d23 = read_gpu_vis_tbl0();
    const bool disk_only_ok =
        (md23.non_fin == 0 && md23.max_abs < 2e-2 && md23.rel_l2 < 1e-2 && md23.cos > 0.9999) &&
        (tbl_after_d23[23] != nullptr) &&
        (pool.expected_gpu_visible_ptr(g0, 0, 23) == tbl_after_d23[23]) &&
        (pool.expected_vram_only_ptr(g0, 0, 23) == nullptr) &&
        (tbl_after_d23[21] == nullptr) && (tbl_after_d23[22] == nullptr);

    const std::vector<float> ref0 = cpu_expert_out(0);
    const std::vector<float> ref21 = cpu_expert_out(21);
    std::vector<float> ref_mix(NIN, 0.0f);
    for (uint32_t i = 0; i < NIN; ++i) ref_mix[i] = 0.7f * ref0[i] + 1.1f * ref21[i] + 0.9f * ref23[i];
    const std::vector<float> got_mix = run_mixed_eval({0, 21, 23}, {0.7f, 1.1f, 0.9f});
    const Metrics mmix = compare(got_mix, ref_mix, (size_t) NIN);
    const bool mix_ok = (mmix.non_fin == 0 && mmix.max_abs < 3e-2 && mmix.rel_l2 < 1e-2 && mmix.cos > 0.9998);

    for (int32_t e = 26; e <= 36; ++e) {
        pool.prepare_disk_experts(ops, l_fast, g0, &e, 1u);
    }
    const std::vector<float> ref37 = cpu_expert_out(37);
    const std::vector<float> got_d37 = run_mixed_eval({37}, {1.0f});
    const Metrics md37 = compare(got_d37, ref37, (size_t) NIN);
    const auto tbl_after_evict = read_gpu_vis_tbl0();
    const bool evict_ok =
        (md37.non_fin == 0 && md37.max_abs < 2e-2 && md37.rel_l2 < 1e-2 && md37.cos > 0.9999) &&
        (tbl_after_evict[23] == nullptr) &&
        (pool.expected_gpu_visible_ptr(g0, 0, 23) == nullptr) &&
        (tbl_after_evict[37] != nullptr) &&
        (pool.expected_gpu_visible_ptr(g0, 0, 37) == tbl_after_evict[37]);

    pool.reset_cold(ops, l_fast);
    const auto tbl_after_reset = read_gpu_vis_tbl0();
    bool reset_disk_ok = (tbl_after_reset[0] != nullptr && tbl_after_reset[20] != nullptr &&
                          tbl_after_reset[21] == nullptr && tbl_after_reset[22] == nullptr);
    for (uint32_t e = 23; e < NE; ++e) {
        if (tbl_after_reset[e] != nullptr || pool.expected_gpu_visible_ptr(g0, 0, e) != nullptr) {
            reset_disk_ok = false;
        }
    }

    // R0.1: Interrupted staging overwriting an OCCUPIED ring slot (after tensor 0 overwrote old owner)
    // AND interrupted table upload -> MUST drain, mark pool corrupted, advance generation, and refuse retry!
    bool r01_overwrite_corrupt_ok = true;
    {
        for (int32_t e = 23; e <= 25; ++e) {  // fill all 3 ring slots
            pool.prepare_disk_experts(ops, l_fast, g0, &e, 1u);
        }
        const uint64_t g_before_ov = pool.residency_generation();
        const int32_t evict_ex = 38;
        ops.fail_copy_queue     = q4_queue_copy;
        ops.fail_copy_countdown = 1;  // tensor 0 overwrites old slot; tensor 1 throws!
        bool threw_ov = false;
        try {
            pool.prepare_disk_experts(ops, l_fast, g0, &evict_ex, 1u);
        } catch (...) {
            threw_ov = true;
        }
        ops.fail_copy_queue     = -1;
        ops.fail_copy_countdown = -1;
        bool retry_refused = false;
        try {
            pool.prepare_disk_experts(ops, l_fast, g0, &evict_ex, 1u);
        } catch (...) {
            retry_refused = true;
        }
        if (!threw_ov || !pool.is_corrupted() || !(pool.residency_generation() > g_before_ov) || !retry_refused) {
            r01_overwrite_corrupt_ok = false;
        }
    }

    // R0.1 + N1.5 + P0-6: Table-upload failures matched by exact pointer-table byte size across ALL 3 tensors
    // (0, 1, 2) and final event_record/event_wait failures:
    //   (a) When recovery drain + table restore succeed on an empty slot, transactional rollback keeps the pool
    //       clean (!is_corrupted()) so an immediate retry succeeds.
    //   (b) When recovery drain/restore also fails, fail-closed quarantine marks corrupted, bumps generation,
    //       and refuses retry!
    bool r01_table_corrupt_ok = true;
    const size_t ptr_tbl_bytes = (size_t) NE * sizeof(const uint8_t *);
    for (int fcase = 0; fcase < 5; ++fcase) {
        // (a) Clean transactional rollback on empty slot when recovery succeeds:
        {
            ExpertPool p_rb;
            const uint32_t gt = p_rb.register_group(0, NE, {&tg, &tu, &td});
            p_rb.finalize(ops, dev_idx, l_fast, 0, {}, per_exp_b * 24ull, per_exp_b * 2ull,
                          {}, {}, nullptr, false);
            const int32_t ex23 = 23;
            if (fcase < 3) {
                ops.fail_copy_queue       = q4_queue_copy;
                ops.fail_copy_match_bytes = ptr_tbl_bytes;
                ops.fail_copy_countdown   = fcase;
            } else if (fcase == 3) {
                ops.event_record_fail_countdown = 1;
            } else {
                ops.event_wait_fail_countdown = 1;
            }
            bool threw_rb = false;
            try {
                p_rb.prepare_disk_experts(ops, l_fast, gt, &ex23, 1u);
            } catch (...) {
                threw_rb = true;
            }
            ops.fail_copy_queue             = -1;
            ops.fail_copy_match_bytes       = 0u;
            ops.fail_copy_countdown         = -1;
            ops.fail_copy_remaining         = 0;
            ops.event_record_fail_countdown = -1;
            ops.event_wait_fail_countdown   = -1;
            bool retry_ok = true;
            try {
                p_rb.prepare_disk_experts(ops, l_fast, gt, &ex23, 1u);
            } catch (...) {
                retry_ok = false;
            }
            if (!threw_rb || p_rb.is_corrupted() || !retry_ok) {
                std::printf("    [5k fcase=%d rb diag] threw=%d corr=%d retry_ok=%d\n",
                            fcase, threw_rb ? 1 : 0, p_rb.is_corrupted() ? 1 : 0, retry_ok ? 1 : 0);
                r01_table_corrupt_ok = false;
            }
            p_rb.release();
        }
        // (b) Rollback failure -> fail-closed quarantine, bumped generation, and refused retry:
        {
            ExpertPool p_tbl;
            const uint32_t gt = p_tbl.register_group(0, NE, {&tg, &tu, &td});
            p_tbl.finalize(ops, dev_idx, l_fast, 0, {}, per_exp_b * 24ull, per_exp_b * 2ull,
                           {}, {}, nullptr, false);
            const uint64_t g_bt = p_tbl.residency_generation();
            const int32_t ex23 = 23;
            if (fcase < 3) {
                // Match pointer-table uploads (ptr_tbl_bytes) for both staged upload AND rollback restore!
                ops.fail_copy_queue       = q4_queue_copy;
                ops.fail_copy_match_bytes = ptr_tbl_bytes;
                ops.fail_copy_countdown   = fcase;
                ops.fail_copy_remaining   = 16;
            } else if (fcase == 3) {
                // Final copy->compute completion event_record (#1) + failed recovery sync -> quarantine!
                ops.event_record_fail_countdown = 1;
                ops.fail_next_sync_dev          = dev_idx;
                ops.fail_sync_remaining         = 4;
            } else {
                // Final copy->compute event_wait (#1) + failed recovery sync -> quarantine!
                ops.event_wait_fail_countdown = 1;
                ops.fail_next_sync_dev        = dev_idx;
                ops.fail_sync_remaining       = 4;
            }
            bool threw_tbl = false;
            try {
                p_tbl.prepare_disk_experts(ops, l_fast, gt, &ex23, 1u);
            } catch (...) {
                threw_tbl = true;
            }
            ops.fail_copy_queue             = -1;
            ops.fail_copy_match_bytes       = 0u;
            ops.fail_copy_countdown         = -1;
            ops.fail_copy_remaining         = 0;
            ops.event_record_fail_countdown = -1;
            ops.event_wait_fail_countdown   = -1;
            ops.fail_next_sync_dev          = -1;
            ops.fail_sync_remaining         = 0;
            bool retry_tbl_refused = false;
            try {
                p_tbl.prepare_disk_experts(ops, l_fast, gt, &ex23, 1u);
            } catch (...) {
                retry_tbl_refused = true;
            }
            if (!threw_tbl || !p_tbl.is_corrupted() || !(p_tbl.residency_generation() > g_bt) || !retry_tbl_refused) {
                std::printf("    [5k fcase=%d diag] threw=%d corr=%d retry=%d\n",
                            fcase, threw_tbl ? 1 : 0, p_tbl.is_corrupted() ? 1 : 0, retry_tbl_refused ? 1 : 0);
                r01_table_corrupt_ok = false;
            }
            p_tbl.release();
        }
    }

    // F5.1.3: Disk ring growth (>32 unique disk experts in one prepare_disk_experts call) + transfer fail +
    //         recovery sync fail MUST keep old ring committed, retain new_ring in deferred_allocs_ (count == 1),
    //         then on release() drain BOTH queues and reclaim new_ring with exact 1x free accounting!
    //         ALSO verify wedged-at-release hands off new_ring to backend adopt_deferred_release with callback!
    bool f513_deferred_ring_ok = true;
    {
        std::atomic<int> live_allocs{0};
        ExpertPool p_grow;
        const uint32_t gg = p_grow.register_group(0, NE, {&tg, &tu, &td});
        p_grow.finalize(
            ops, dev_idx, l_fast, 0, {}, per_exp_b * 2ull, per_exp_b * 2ull,
            [&](uint64_t, q4_mem) { live_allocs.fetch_add(1, std::memory_order_relaxed); },
            [&](q4_mem) noexcept { live_allocs.fetch_sub(1, std::memory_order_relaxed); },
            nullptr, false);
        const int live_after_fin = live_allocs.load(std::memory_order_relaxed);
        // 34 distinct disk experts (4..37) > initial 32-slot ring -> triggers grow_ring = true!
        std::vector<int32_t> sel34(34);
        for (int i = 0; i < 34; ++i) sel34[i] = 4 + i;
        ops.fail_copy_queue     = q4_queue_copy;
        ops.fail_copy_countdown = 1;
        ops.fail_next_sync_dev  = dev_idx;
        ops.fail_sync_remaining = 4;  // fail recovery sync in run_device_swap_fence -> copy_drained = false!
        bool grow_threw = false;
        try {
            p_grow.prepare_disk_experts(ops, l_fast, gg, sel34.data(), sel34.size());
        } catch (...) {
            grow_threw = true;
        }
        ops.fail_copy_queue     = -1;
        ops.fail_copy_countdown = -1;
        ops.fail_next_sync_dev  = -1;
        ops.fail_sync_remaining = 0;
        // Both old ring and deferred new_ring are still live (live_allocs == live_after_fin + 1)!
        const bool retained_ok = grow_threw && p_grow.is_corrupted() && (p_grow.deferred_alloc_count() == 1u) &&
                                 (live_allocs.load(std::memory_order_relaxed) == live_after_fin + 1);
        ops.reset_sync_counts();
        p_grow.release();
        const bool drained_release_ok =
            (p_grow.deferred_alloc_count() == 0u) && (live_allocs.load(std::memory_order_relaxed) == 0) &&
            (ops.sync_successes_by_queue[q4_queue_compute].load(std::memory_order_relaxed) > 0u) &&
            (ops.sync_successes_by_queue[q4_queue_copy].load(std::memory_order_relaxed) > 0u);
        if (!retained_ok || !drained_release_ok) {
            std::printf("    [5k F5.1.3 drain diag] retained=%d drained=%d live=%d\n",
                        retained_ok ? 1 : 0, drained_release_ok ? 1 : 0, live_allocs.load());
            f513_deferred_ring_ok = false;
        }

        // Case 2: sync STILL fails at pool.release() -> adopt_deferred_release invokes reclaim callback at backend teardown!
        // Case 3 (F5.1.3): failed adoption retains entry across release() AND transfers to surviving ops_ on ~ExpertPool(),
        //                  failed native free (MAYA_TEST_Q4G_FREE_FAIL=1) keeps GPU tracking intact for adoption,
        //                  AND successful free with wait error decrements once without double-adoption!
        // Case 4 (F6.1.2): host metadata allocation fault injection (vec / map / reg_map) on pinned/mapped/device alloc!
        if (const maya_backend_ops_v1 * tbl_d = maya_gpu_ops_v1()) {
            static std::atomic<int> g_f513_cb_hits{0};
            g_f513_cb_hits.store(0, std::memory_order_relaxed);
            q4::gpu_backend_options dopts{};
            dopts.devices = {base_ops.info(dev_idx).index};
            std::unique_ptr<q4_dev_ops> iso_d = q4::open_backend(tbl_d, dopts);
            FaultInjectingDevOps fops_d(*iso_d);
            fops_d.force_discrete_dev = 0;
            q4_launch ld0{0, q4_queue_compute, {}};
            ld0.mode.fast = true;
            std::atomic<int> local_live{0};
            {
                ExpertPool p_wedged;
                const uint32_t gw = p_wedged.register_group(0, NE, {&tg, &tu, &td});
                p_wedged.set_deferred_reclaim_hooks(
                    [](void *) noexcept { g_f513_cb_hits.fetch_add(1, std::memory_order_relaxed); },
                    nullptr,
                    [&](q4_mem) noexcept { local_live.fetch_sub(1, std::memory_order_relaxed); });
                p_wedged.finalize(
                    fops_d, 0, ld0, 0, {}, per_exp_b * 2ull, per_exp_b * 2ull,
                    [&](uint64_t, q4_mem) { local_live.fetch_add(1, std::memory_order_relaxed); },
                    [&](q4_mem) noexcept { local_live.fetch_sub(1, std::memory_order_relaxed); },
                    nullptr, false);
                fops_d.fail_copy_queue     = q4_queue_copy;
                fops_d.fail_copy_countdown = 1;
                fops_d.fail_next_sync_dev  = 0;
                fops_d.fail_sync_remaining = 8;  // fail recovery sync AND release() sync!
                try { p_wedged.prepare_disk_experts(fops_d, ld0, gw, sel34.data(), sel34.size()); } catch (...) {}
                fops_d.fail_copy_queue     = -1;
                fops_d.fail_copy_countdown = -1;
                p_wedged.release();
                fops_d.fail_next_sync_dev  = -1;
                fops_d.fail_sync_remaining = 0;
            }
            const int cb_before = g_f513_cb_hits.load(std::memory_order_relaxed);
            const int loc_after = local_live.load(std::memory_order_relaxed);
            iso_d.reset();  // native teardown drains & frees deferred ring -> callback fires exactly once!
            const int cb_after = g_f513_cb_hits.load(std::memory_order_relaxed);
            if (!(cb_before == 0 && loc_after == 0 && cb_after == 1)) {
                std::printf("    [5k F5.1.3 wedge diag] cb0=%d loc=%d cb1=%d\n", cb_before, loc_after, cb_after);
                f513_deferred_ring_ok = false;
            }

            // Case 3a: Failed adoption on ExpertPool MUST retain entry across release() AND transfer to surviving
            //          owner across ~ExpertPool(), reclaiming cleanly when owner retries!
            static std::atomic<int> g_f513_na_hits{0};
            g_f513_na_hits.store(0, std::memory_order_relaxed);
            {
                std::unique_ptr<q4_dev_ops> iso_na = q4::open_backend(tbl_d, dopts);
                std::atomic<int> na_live{0};
                bool na_kept_on_release = false;
                bool na_transferred_on_dtor = false;
                {
                    FaultInjectingDevOps fops_na(*iso_na);
                    fops_na.force_discrete_dev = 0;
                    {
                        ExpertPool p_na;
                        const uint32_t gna = p_na.register_group(0, NE, {&tg, &tu, &td});
                        p_na.set_deferred_reclaim_hooks(
                            [](void *) noexcept { g_f513_na_hits.fetch_add(1, std::memory_order_relaxed); },
                            nullptr,
                            [&](q4_mem) noexcept { na_live.fetch_sub(1, std::memory_order_relaxed); });
                        p_na.finalize(
                            fops_na, 0, ld0, 0, {}, per_exp_b * 2ull, per_exp_b * 2ull,
                            [&](uint64_t, q4_mem) { na_live.fetch_add(1, std::memory_order_relaxed); },
                            [&](q4_mem) noexcept { na_live.fetch_sub(1, std::memory_order_relaxed); },
                            nullptr, false);
                        fops_na.fail_copy_queue     = q4_queue_copy;
                        fops_na.fail_copy_countdown = 1;
                        fops_na.fail_next_sync_dev  = 0;
                        fops_na.fail_sync_remaining = 8;
                        fops_na.fail_adopt_deferred = true;
                        try { p_na.prepare_disk_experts(fops_na, ld0, gna, sel34.data(), sel34.size()); } catch (...) {}
                        fops_na.fail_copy_queue     = -1;
                        fops_na.fail_copy_countdown = -1;
                        p_na.release();  // adoption refused -> MUST keep deferred_alloc_count() == 1!
                        na_kept_on_release = (p_na.deferred_alloc_count() == 1u) &&
                                             (na_live.load(std::memory_order_relaxed) == 1);
                    }  // ~ExpertPool() transfers surviving record to fops_na!
                    na_transferred_on_dtor = (fops_na.retained_unadopted_count() == 1u) &&
                                             (g_f513_na_hits.load(std::memory_order_relaxed) == 0);
                }  // ~FaultInjectingDevOps retries retained release -> adopts/frees via iso_na!
                iso_na.reset();
                const bool na_final_ok = na_kept_on_release && na_transferred_on_dtor &&
                                         (g_f513_na_hits.load(std::memory_order_relaxed) == 1);
                if (!na_final_ok) {
                    std::printf("    [5k F5.1.3 failed-adopt diag] kept=%d xfer=%d hits=%d\n",
                                na_kept_on_release ? 1 : 0, na_transferred_on_dtor ? 1 : 0,
                                g_f513_na_hits.load(std::memory_order_relaxed));
                    f513_deferred_ring_ok = false;
                }
            }

            // Case 3b: Failed native free (MAYA_TEST_Q4G_FREE_FAIL=1) MUST keep GPU tracking intact so
            //          adopt_deferred_release finds the entry and reclaims it on clean teardown!
            static std::atomic<int> g_f513_ff_hits{0};
            g_f513_ff_hits.store(0, std::memory_order_relaxed);
            {
                std::unique_ptr<q4_dev_ops> iso_ff = q4::open_backend(tbl_d, dopts);
                void * dp_ff = iso_ff->alloc(0, 4096u, q4_mem::device);
                q4_release_outcome r_ff{};
                {
                    ScopedEnvVar eff("MAYA_TEST_Q4G_FREE_FAIL", "1");
                    r_ff = iso_ff->release_checked(0, dp_ff, q4_mem::device, nullptr);
                }
                const bool ff_adopted = iso_ff->adopt_deferred_release(
                    0, dp_ff, q4_mem::device,
                    [](void *) noexcept { g_f513_ff_hits.fetch_add(1, std::memory_order_relaxed); }, nullptr);
                const int hits_pre = g_f513_ff_hits.load(std::memory_order_relaxed);
                iso_ff.reset();
                const int hits_post = g_f513_ff_hits.load(std::memory_order_relaxed);
                if (r_ff.freed || !r_ff.had_error || !ff_adopted || hits_pre != 0 || hits_post != 1) {
                    std::printf("    [5k F5.1.3 fail-free diag] freed=%d err=%d adopt=%d h0=%d h1=%d\n",
                                r_ff.freed ? 1 : 0, r_ff.had_error ? 1 : 0, ff_adopted ? 1 : 0, hits_pre, hits_post);
                    f513_deferred_ring_ok = false;
                }
            }

            // Case 3c: Successful free with wait error MUST decrement once and NOT adopt/double-free!
            static std::atomic<int> g_f513_we_hits{0};
            g_f513_we_hits.store(0, std::memory_order_relaxed);
            {
                std::unique_ptr<q4_dev_ops> iso_we = q4::open_backend(tbl_d, dopts);
                FaultInjectingDevOps fops_we(*iso_we);
                fops_we.force_discrete_dev = 0;
                std::atomic<int> we_live{0};
                ExpertPool p_we;
                (void) p_we.register_group(0, NE, {&tg, &tu, &td});
                p_we.set_deferred_reclaim_hooks(
                    [](void *) noexcept { g_f513_we_hits.fetch_add(1, std::memory_order_relaxed); },
                    nullptr,
                    [&](q4_mem) noexcept { we_live.fetch_sub(1, std::memory_order_relaxed); });
                p_we.finalize(
                    fops_we, 0, ld0, 0, {}, per_exp_b * 2ull, per_exp_b * 2ull,
                    [&](uint64_t, q4_mem) { we_live.fetch_add(1, std::memory_order_relaxed); },
                    [&](q4_mem) noexcept { we_live.fetch_sub(1, std::memory_order_relaxed); },
                    nullptr, false);
                fops_we.inject_freed_with_wait_err = true;
                p_we.release();
                fops_we.inject_freed_with_wait_err = false;
                const int live_we = we_live.load(std::memory_order_relaxed);
                iso_we.reset();
                const int cb_we = g_f513_we_hits.load(std::memory_order_relaxed);
                if (live_we != 0 || cb_we != 0 || p_we.deferred_alloc_count() != 0u) {
                    std::printf("    [5k F5.1.3 freed+wait-err diag] live=%d cb=%d def=%zu\n",
                                live_we, cb_we, p_we.deferred_alloc_count());
                    f513_deferred_ring_ok = false;
                }
            }

            // Case 4 (F6.1.2): Host metadata allocation fault injection (vec & map) on pinned, mapped, and device
            //                  allocations MUST roll back native pages cleanly and leave backend healthy!
            {
                std::unique_ptr<q4_dev_ops> iso_af = q4::open_backend(tbl_d, dopts);
                bool af_ok = true;
                for (q4_mem k : {q4_mem::host_pinned, q4_mem::host_mapped}) {
                    bool threw = false;
                    {
                        ScopedEnvVar eaf("MAYA_TEST_Q4G_ALLOC_FAULT", "vec");
                        try {
                            void * p = iso_af->alloc(0, 4096u, k);
                            if (p != nullptr) iso_af->release(0, p, k);
                        } catch (...) {
                            threw = true;
                        }
                    }
                    if (!threw) {
                        std::printf("    [5k F6.1.2 diag] mode=vec kind=%d did not throw\n", (int) k);
                        af_ok = false;
                    }
                }
                for (q4_mem k : {q4_mem::host_pinned, q4_mem::host_mapped, q4_mem::device}) {
                    bool threw = false;
                    {
                        ScopedEnvVar eaf("MAYA_TEST_Q4G_ALLOC_FAULT", "map");
                        try {
                            void * p = iso_af->alloc(0, 4096u, k);
                            if (p != nullptr) iso_af->release(0, p, k);
                        } catch (...) {
                            threw = true;
                        }
                    }
                    if (!threw) {
                        std::printf("    [5k F6.1.2 diag] mode=map kind=%d did not throw\n", (int) k);
                        af_ok = false;
                    }
                }
                if (iso_af->info(0).backend != "hip") {
                    for (const char * mode : {"vec", "reg_map"}) {
                        bool threw = false;
                        {
                            ScopedEnvVar eaf("MAYA_TEST_Q4G_ALLOC_FAULT", mode);
                            try {
                                void * p = iso_af->alloc(0, 4096u, q4_mem::host_registered);
                                if (p != nullptr) iso_af->release(0, p, q4_mem::host_registered);
                            } catch (...) {
                                threw = true;
                            }
                        }
                        if (!threw) {
                            std::printf("    [5k F6.1.2 diag] mode=%s kind=host_registered did not throw\n", mode);
                            af_ok = false;
                        }
                    }
                }
                // Verify backend remains completely clean & functional after all injected allocation failures!
                void * p_ok = iso_af->alloc(0, 4096u, q4_mem::host_pinned);
                iso_af->release(0, p_ok, q4_mem::host_pinned);
                iso_af.reset();
                if (!af_ok) f513_deferred_ring_ok = false;
            }
        }
    }

    // G0.1 / N1.5: Production gpu_model mixed VRAM + RAM + Disk callback parity AND explicit 3-tier execution proof!
    bool prod_vram_ram_disk_ok = true;
    {
        using maya::e2e::gpu_model;
        ScopedTempDir tmp_g("maya_fix5_g01_prod");
        const std::string gpath = tmp_g.file("tiny_hy4_g01.gguf");
        write_tiny_hy4_gguf(gpath);
        auto src   = maya::loader::gguf_source::open(gpath);
        auto files = maya::loader::make_model_files(*src);
        static const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size = sizeof view; view.format = "gguf"; view.architecture = src->architecture().c_str();
        auto mod  = reg.select(view);
        auto inst = maya::loader::create(mod, nullptr, &files->files);
        auto geom = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, files->files.n_layer);
        if (binder.bind(mod, inst.get(), geom) != 0) {
            prod_vram_ram_disk_ok = false;
        } else {
            const uint32_t prompt[16] = {1u, 5u, 12u, 17u, 23u, 31u, 42u, 55u,
                                         2u, 7u, 14u, 19u, 29u, 37u, 47u, 61u};
            std::vector<float> ref_l;
            {
                ScopedEnvVar e1("MAYA_Q4_GPU_EXPERTS_VRAM", nullptr);
                ScopedEnvVar e2("MAYA_Q4_GPU_EXPERTS_RAM", nullptr);
                auto mref = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, base_ops, dev_idx, false);
                mref->preload_weights(16u);
                ref_l = mref->forward(prompt, 16u);
            }
            ScopedEnvVar ev("MAYA_Q4_GPU_EXPERTS_VRAM", "50");
            ScopedEnvVar er("MAYA_Q4_GPU_EXPERTS_RAM", "25");
            FaultInjectingDevOps mops(base_ops);
            mops.force_discrete_dev = dev_idx;
            auto mmix_m = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, mops, dev_idx, false);
            mmix_m->preload_weights(16u);
            const std::vector<float> got_l = mmix_m->forward(prompt, 16u);
            const auto st = mmix_m->stats();
            const Metrics ml = compare(got_l, ref_l, (size_t) mmix_m->n_vocab());
            // N1.5: Assert ALL THREE tiers were allocated AND actively exercised during the prompt:
            //   VRAM (expert_vram_slots > 0 & GPU submissions > 0 & cpu_ram_evals < 32 total selections),
            //   RAM  (expert_ram_slots > 0 & expert_cpu_ram_evals > 0),
            //   Disk (expert_disk_slots > 0 & expert_swap_fences > 0 disk-ring staging).
            const bool real_hits_ok =
                (st.expert_vram_slots > 0u && st.expert_ram_slots > 0u && st.expert_disk_slots > 0u) &&
                (st.expert_cpu_ram_evals > 0u && st.expert_cpu_ram_evals < 32u) &&
                (st.expert_swap_fences > 0u) && (mops.submissions.load(std::memory_order_relaxed) > 0u);
            if (!real_hits_ok || ml.non_fin != 0 || ml.max_abs > 1e-2 || ml.rel_l2 > 1e-2) {
                std::printf("    [5k prod diag] vram=%llu ram=%llu(cpu=%llu) disk=%llu(fences=%llu) sub=%llu max=%.3e\n",
                            (unsigned long long) st.expert_vram_slots,
                            (unsigned long long) st.expert_ram_slots, (unsigned long long) st.expert_cpu_ram_evals,
                            (unsigned long long) st.expert_disk_slots, (unsigned long long) st.expert_swap_fences,
                            (unsigned long long) mops.submissions.load(std::memory_order_relaxed),
                            ml.max_abs);
                prod_vram_ram_disk_ok = false;
            }
        }
    }

    check(tiers_ok && r01_empty_retry_ok && disk_only_ok && mix_ok && evict_ok && reset_disk_ok &&
              r01_overwrite_corrupt_ok && r01_table_corrupt_ok && f513_deferred_ring_ok && prod_vram_ram_disk_ok,
          "G0.1/R0.1/F5.1.3 Mixed VRAM+RAM+Disk (pool + production gpu_model), table 0/1/2 + event/wait fail & deferred ring reclaim");

    lane.release_device(ops, dev_idx);
    pool.release();
    ops.release(dev_idx, dx, q4_mem::device);
    ops.release(dev_idx, dsel, q4_mem::device);
    ops.release(dev_idx, dwts, q4_mem::device);
    ops.release(dev_idx, dact, q4_mem::device);
    ops.release(dev_idx, dlan, q4_mem::device);
    ops.release(dev_idx, dsh, q4_mem::device);
    ops.release(dev_idx, dout, q4_mem::device);
}

// -----------------------------------------------------------------------------
// 5l-1: Real production gpu_model mutation-boundary & post-quarantine refusal regression
//       across ALL remaining gated public entry points (single-device).
// -----------------------------------------------------------------------------
void run_production_gpu_model_quarantine_test(q4_dev_ops & ops, int dev_idx) {
    using namespace maya::exec;
    using maya::e2e::gpu_model;
    ScopedTempDir tmp("maya_fix4_prod_q");
    const std::string gguf_path = tmp.file("tiny_hy4.gguf");
    write_tiny_hy4_gguf(gguf_path);

    auto src   = maya::loader::gguf_source::open(gguf_path);
    auto files = maya::loader::make_model_files(*src);
    static const auto reg = maya::loader::builtin_registry({});
    maya_file_view view{};
    view.struct_size = sizeof view; view.format = "gguf"; view.architecture = src->architecture().c_str();
    auto mod  = reg.select(view);
    auto inst = maya::loader::create(mod, nullptr, &files->files);
    auto geom = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    if (binder.bind(mod, inst.get(), geom) != 0) {
        check(false, "P0.4 production gpu_model binder failed");
        return;
    }

    FaultInjectingDevOps fops(ops);
    fops.force_discrete_dev = dev_idx;
    ScopedEnvVar env_pct("MAYA_Q4_GPU_EXPERTS_VRAM", "50");

    auto model = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops, dev_idx, false);
    auto peer  = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops, dev_idx, false);
    model->set_graph_capture(true);
    model->preload_weights(16u);
    peer->preload_weights(16u);

    const uint32_t prompt[3] = {1u, 5u, 12u};
    const std::vector<float> ref_logits = model->forward(prompt, 3u);
    const auto st0 = model->stats();
    const bool mixed_ok = (st0.expert_vram_slots > 0u && st0.expert_ram_slots > 0u);
    const q4_dev_info di = fops.info(dev_idx);
    const uint64_t huge_req = di.mem_free > (256ull << 20) ? (di.mem_free - (64ull << 20)) : (di.mem_free + (1ull << 20));

    // 0) P0.4 live swap failure (note_and_rebalance 2-phase transactional rollback + rollback-failure quarantine):
    //    (a) When Phase 2 H2D throws while rollback copy/sync succeeds, pool rolls back cleanly (!is_corrupted()).
    //    (b) When Phase 2 H2D AND rollback copy both throw, pool MUST drain safely, mark corrupted, advance
    //        generation, and refuse further rebalance!
    bool live_swap_fail_ok = true;
    {
        // Clear outer MAYA_Q4_GPU_EXPERTS_VRAM=50 so integer (total/100)*50 rounding on 4 small experts
        // cannot undercut per_e * 2ull and spill expert 3 to Disk!
        ScopedEnvVar clear_swap_pct("MAYA_Q4_GPU_EXPERTS_VRAM", nullptr);
        const uint32_t LNE = 4, LNIN = 128, LNOUT = 64;
        const size_t lrb = q4::row_bytes(q4::T_Q8_0, LNIN);
        std::vector<uint8_t> lw((size_t) LNE * LNOUT * lrb, 0u);
        q4::gguf_tensor lt{};
        lt.name = "blk.0.ffn_gate_exps.weight"; lt.n_dims = 3;
        lt.ne[0] = LNIN; lt.ne[1] = LNOUT; lt.ne[2] = LNE; lt.ne[3] = 1;
        lt.type = q4::T_Q8_0; lt.data = lw.data(); lt.nbytes = lw.size();
        FaultInjectingDevOps sops(ops);
        sops.force_discrete_dev = dev_idx;
        q4_launch sl{dev_idx, q4_queue_compute, {}};
        const uint64_t per_e = (uint64_t) LNOUT * lrb;
        const int32_t hot_ram[4] = {2, 2, 2, 2};
        // (a) Clean 2-phase transactional rollback when recovery succeeds:
        {
            ExpertPool sp_rb;
            const uint32_t sg = sp_rb.register_group(0, LNE, {&lt});
            sp_rb.finalize(sops, dev_idx, sl, 0, {}, per_e * 2ull, per_e * 2ull, {}, {}, nullptr, false);
            sops.fail_copy_queue     = q4_queue_copy;
            sops.fail_copy_countdown = 1;
            bool rb_threw = false;
            try {
                (void) sp_rb.note_and_rebalance(sops, sl, sg, hot_ram, 4u, 1u, 1u);
            } catch (...) {
                rb_threw = true;
            }
            sops.fail_copy_queue     = -1;
            sops.fail_copy_countdown = -1;
            sops.fail_copy_remaining = 0;
            uint32_t retry_sw = 0u;
            bool retry_ok = true;
            try {
                retry_sw = sp_rb.note_and_rebalance(sops, sl, sg, hot_ram, 4u, 1u, 1u);
            } catch (...) {
                retry_ok = false;
            }
            if (!rb_threw || sp_rb.is_corrupted() || !retry_ok || retry_sw == 0u) {
                std::printf("    [5l-1 swap-rb diag] threw=%d corr=%d retry_ok=%d sw=%u\n",
                            rb_threw ? 1 : 0, sp_rb.is_corrupted() ? 1 : 0, retry_ok ? 1 : 0, retry_sw);
                live_swap_fail_ok = false;
            }
            sp_rb.release();
        }
        // (b) Rollback failure during Phase 2 H2D -> MUST quarantine, bump gen, and refuse retry:
        {
            ExpertPool sp;
            const uint32_t sg = sp.register_group(0, LNE, {&lt});
            sp.finalize(sops, dev_idx, sl, 0, {}, per_e * 2ull, per_e * 2ull, {}, {}, nullptr, false);
            const uint64_t gen0_s = sp.residency_generation();
            // Copy #0 is Phase 1 D2H; Copy #1 is Phase 2 H2D (throws), and rollback Copy #2 also throws!
            sops.fail_copy_queue     = q4_queue_copy;
            sops.fail_copy_countdown = 1;
            sops.fail_copy_remaining = 4;
            bool swap_threw = false;
            try {
                (void) sp.note_and_rebalance(sops, sl, sg, hot_ram, 4u, 1u, 1u);
            } catch (...) {
                swap_threw = true;
            }
            sops.fail_copy_queue     = -1;
            sops.fail_copy_countdown = -1;
            sops.fail_copy_remaining = 0;
            bool post_swap_refused = false;
            try {
                (void) sp.note_and_rebalance(sops, sl, sg, hot_ram, 4u, 1u, 1u);
            } catch (...) {
                post_swap_refused = true;
            }
            if (!swap_threw || !sp.is_corrupted() || !(sp.residency_generation() > gen0_s) || !post_swap_refused) {
                std::printf("    [5l-1 swap-q diag] threw=%d corr=%d gen=%llu->%llu ref=%d\n",
                            swap_threw ? 1 : 0, sp.is_corrupted() ? 1 : 0,
                            (unsigned long long) gen0_s, (unsigned long long) sp.residency_generation(),
                            post_swap_refused ? 1 : 0);
                live_swap_fail_ok = false;
            }
            sp.release();
        }
    }

    // 0b) Valid control calls BEFORE quarantine (proves saved blobs, steering, reset, window_keep, snapshot work when healthy)!
    std::vector<uint8_t> saved_state, saved_fixed;
    q4::steer_table valid_steer{};
    valid_steer.kind   = q4::steer_kind::control_vector;
    valid_steer.n_embd = (int32_t) geom.n_embd;
    valid_steer.add    = true;
    valid_steer.dir.assign((size_t) files->files.n_layer * (size_t) geom.n_embd, 0.01f);
    valid_steer.scale.assign((size_t) files->files.n_layer, 0.1f);
    bool pre_controls_ok = true;
    try {
        model->save_state(saved_state);
        model->save_fixed_state(saved_fixed);
        model->set_steer(valid_steer);
        std::vector<float> win_l;
        model->reset();
        model->forward_all(prompt, 3u, /*verify_window=*/true, &win_l, nullptr);
        model->window_keep(1u);
        model->snapshot_kda_slot(0u);
        model->reset();
        const std::vector<float> ctrl_l = model->forward(prompt, 3u);
        if (ctrl_l.size() != ref_logits.size() || saved_state.empty() || saved_fixed.empty()) {
            pre_controls_ok = false;
        }
        // Clear steering back to neutral so ref_logits comparison in step 1 stays exact!
        q4::steer_table zero_steer = valid_steer;
        std::fill(zero_steer.scale.begin(), zero_steer.scale.end(), 0.0f);
        model->set_steer(zero_steer);
    } catch (const std::exception & ex) {
        std::printf("    [5l-1 pre_controls diag] %s\n", ex.what());
        pre_controls_ok = false;
    } catch (...) {
        pre_controls_ok = false;
    }

    // 1) Pre-mutation host failure (PreReserveSlotExtend): throws WITHOUT corrupting or making unusable!
    model->set_expert_pool_test_mutation_fault_once(ExpertPool::MutationFaultPoint::PreReserveSlotExtend);
    bool pre_threw = false;
    try {
        (void) model->check_late_vram_alloc(huge_req, LateAllocKind::KvGrow, false);
    } catch (...) {
        pre_threw = true;
    }
    const bool pre_coherent = pre_threw && !model->is_unusable();
    model->reset();
    const std::vector<float> after_pre = model->forward(prompt, 3u);
    const Metrics m_pre = compare(after_pre, ref_logits, (size_t) model->n_vocab());

    // 2) Post-mutation reclamation failure (PostMutateReclaim): MUST throw, bump residency gen,
    //    mark model unusable, and refuse ALL remaining gated public entry points with quarantine reason
    //    AND STRICTLY ZERO backend submissions!
    const uint64_t gen_before = model->expert_residency_generation();
    model->set_expert_pool_test_mutation_fault_once(ExpertPool::MutationFaultPoint::PostMutateReclaim);
    bool post_threw = false;
    try {
        (void) model->check_late_vram_alloc(huge_req, LateAllocKind::KvGrow, false);
    } catch (...) {
        post_threw = true;
    }
    const bool quarantined = post_threw && model->is_unusable() && (model->expert_residency_generation() > gen_before);

    bool all_gated_refused = true;
    bool zero_submissions_ok = true;
    auto expect_refused = [&](const char * what, const auto & fn) {
        const uint64_t sub0 = fops.submissions.load(std::memory_order_relaxed);
        bool threw = false;
        bool has_reason = false;
        try {
            fn();
        } catch (const std::exception & ex) {
            threw = true;
            const std::string msg = ex.what();
            has_reason = (msg.find("unusable") != std::string::npos || msg.find("quarant") != std::string::npos);
        } catch (...) {
            threw = true;
        }
        const uint64_t sub1 = fops.submissions.load(std::memory_order_relaxed);
        if (!threw || !has_reason) {
            std::printf("    [5l-1 diag] %s threw=%d has_reason=%d\n", what, threw ? 1 : 0, has_reason ? 1 : 0);
            all_gated_refused = false;
        }
        if (sub1 != sub0) {
            std::printf("    [5l-1 diag] %s submitted %" PRIu64 " backend ops while quarantined!\n", what, sub1 - sub0);
            zero_submissions_ok = false;
        }
    };
    q4::rgb_image dummy_img{};
    dummy_img.width = 4; dummy_img.height = 4; dummy_img.rgb.assign(4 * 4 * 3, 0u);
    expect_refused("set_steer", [&]() { model->set_steer(valid_steer); });
    expect_refused("reset", [&]() { model->reset(); });
    expect_refused("snapshot_kda_slot", [&]() { model->snapshot_kda_slot(0u); });
    expect_refused("window_keep", [&]() { model->window_keep(1u); });
    expect_refused("select_slot", [&]() { model->select_slot(0u); });
    expect_refused("free_slot", [&]() { model->free_slot(0u); });
    expect_refused("forward", [&]() { (void) model->forward(prompt, 3u); });
    expect_refused("forward_argmax", [&]() { (void) model->forward_argmax(7u); });
    expect_refused("preload_weights", [&]() { model->preload_weights(16u); });
    expect_refused("reset_expert_pool_cold", [&]() { model->reset_expert_pool_cold(); });
    expect_refused("stage_xfer_ptr", [&]() { (void) model->stage_xfer_ptr(0u, 1u); });
    expect_refused("copy_stage_xfer_to_stream", [&]() { model->copy_stage_xfer_to_stream(0u, 1u); });
    expect_refused("stage_remote_yoco_kv_from(dst)", [&]() { (void) model->stage_remote_yoco_kv_from(*peer, dev_idx, 0u, 1u); });
    expect_refused("stage_remote_yoco_kv_from(src)", [&]() { (void) peer->stage_remote_yoco_kv_from(*model, dev_idx, 0u, 1u); });
    expect_refused("load_state(valid)", [&]() { model->load_state(saved_state.data(), saved_state.size()); });
    expect_refused("restore_fixed_state(valid)", [&]() { model->restore_fixed_state(saved_fixed.data(), saved_fixed.size()); });
    expect_refused("vision_lend", [&]() { (void) model->vision_lend(1024u); });
    expect_refused("encode_image", [&]() { (void) model->encode_image(dummy_img, 0, nullptr); });
    expect_refused("copy_slot", [&]() { model->copy_slot(0u, 1u); });
    expect_refused("attach_shared_prefix", [&]() { (void) model->attach_shared_prefix(prompt, 3u); });
    expect_refused("hy4_tp_layer_attn", [&]() { (void) model->hy4_tp_layer_attn(0u, 1u, 0u); });
    expect_refused("hy4_tp_layer_ffn", [&]() { (void) model->hy4_tp_layer_ffn(0u, 1u, false); });
    expect_refused("hy4_dfly2_record_external_snap(dst)", [&]() { model->hy4_dfly2_record_external_snap_from(*peer, dev_idx, 0u, 1u); });
    expect_refused("hy4_dfly2_record_external_snap(src)", [&]() { peer->hy4_dfly2_record_external_snap_from(*model, dev_idx, 0u, 1u); });
    expect_refused("hy4_stream_dfly2_taps(dst)", [&]() { (void) model->hy4_stream_dfly2_taps_from(*peer, dev_idx, 0u, 1u); });
    expect_refused("hy4_stream_dfly2_taps(src)", [&]() { (void) peer->hy4_stream_dfly2_taps_from(*model, dev_idx, 0u, 1u); });

    // P0.4 Fix 6: ALL remaining public mutators, host-staging/shared-KV, device-copying state/tap/snap reads,
    // rewind/capture/dispatch config mutations, DFlash taps & vision setup MUST throw quarantine reason with
    // ZERO backend submissions AND preserve original host-visible state!
    const uint32_t pos_before     = model->position();
    const uint32_t pf_chunk_before = model->prefill_chunk_size();
    const bool     gc_before      = model->graph_capture_enabled();
    const bool     bgc_before     = model->batch_graph_capture_enabled();
    const bool     ab_before      = model->ablate_active();
    const bool     exl3_before    = model->has_ds4_exl3_spec();
    const bool     dft_before     = model->dflash_taps_active();
    const uint64_t vcap_before    = model->vision_lend_cap();
    const bool     eram_before    = model->engram_ram();
    const bool     crl_before     = model->cpu_ram_lane_enabled();

    maya::exec::Ds4Exl3Spec valid_exl3{};
    valid_exl3.target_bpw = 3.0;
    maya::exec::Ds4Exl3TensorSpec ts_exl3{};
    ts_exl3.name = "blk.0.attn_q.weight";
    ts_exl3.n_out = 16; ts_exl3.n_in = 256; ts_exl3.bits_x2 = 6; ts_exl3.has_hadamard = false;
    ts_exl3.packed_bytes.assign(ts_exl3.expected_bytes(), 0u);
    valid_exl3.add_tensor(std::move(ts_exl3));
    std::vector<uint8_t> tmp_out_state, tmp_out_fixed;
    expect_refused("attach_ds4_exl3_spec", [&]() { model->attach_ds4_exl3_spec(valid_exl3); });
    expect_refused("prepare_for_gguf_unmap", [&]() { model->prepare_for_gguf_unmap(); });
    expect_refused("try_release_gguf_mmap", [&]() { (void) model->try_release_gguf_mmap(0ull); });
    expect_refused("attach_shared_tp_host_kv", [&]() { model->attach_shared_tp_host_kv(0u, nullptr); });
    expect_refused("save_state", [&]() { model->save_state(tmp_out_state); });
    expect_refused("save_fixed_state", [&]() { model->save_fixed_state(tmp_out_fixed); });
    expect_refused("last_tap", [&]() { (void) model->last_tap(0u); });
    expect_refused("read_dfly2_snap_row", [&]() { (void) model->read_dfly2_snap_row(0u); });
    expect_refused("rewind", [&]() { model->rewind(0u); });
    expect_refused("set_graph_capture", [&]() { model->set_graph_capture(true); });
    expect_refused("set_batch_graph_capture", [&]() { model->set_batch_graph_capture(true); });
    expect_refused("set_verify_window_mode", [&]() { model->set_verify_window_mode(true); });
    expect_refused("set_ablate_active", [&]() { model->set_ablate_active(true); });
    expect_refused("set_max_layers", [&]() { model->set_max_layers(1u); });
    expect_refused("attach_side_table", [&]() { model->attach_side_table(nullptr); });
    expect_refused("set_prefill_chunk_size", [&]() { model->set_prefill_chunk_size(pf_chunk_before + 32u); });
    expect_refused("configure_dflash_taps", [&]() { (void) model->configure_dflash_taps({0}); });
    expect_refused("init_vision_lender", [&]() { (void) model->init_vision_lender(1024u, 14u, 2u); });
    expect_refused("check_late_vram_alloc", [&]() { (void) model->check_late_vram_alloc(4096u, LateAllocKind::KvGrow, false); });
    expect_refused("set_engram_ram", [&]() { model->set_engram_ram(!eram_before); });
    expect_refused("set_vram_reserve", [&]() { model->set_vram_reserve(128ull << 20); });
    expect_refused("set_cpu_ram_lane", [&]() { model->set_cpu_ram_lane(!crl_before, 2); });
    expect_refused("set_expert_hysteresis", [&]() { model->set_expert_hysteresis(10u, 20u); });
    expect_refused("ds4_tp_reclaim_for_decode", [&]() { (void) model->ds4_tp_reclaim_for_decode(); });
    expect_refused("get_dflash_gpu_ctx", [&]() { (void) model->get_dflash_gpu_ctx(); });

    const bool state_preserved_ok =
        (model->position() == pos_before) &&
        (model->prefill_chunk_size() == pf_chunk_before) &&
        (model->graph_capture_enabled() == gc_before) &&
        (model->batch_graph_capture_enabled() == bgc_before) &&
        (model->ablate_active() == ab_before) &&
        (model->has_ds4_exl3_spec() == exl3_before) &&
        (model->dflash_taps_active() == dft_before) &&
        (model->vision_lend_cap() == vcap_before) &&
        (model->engram_ram() == eram_before) &&
        (model->cpu_ram_lane_enabled() == crl_before) &&
        tmp_out_state.empty() && tmp_out_fixed.empty();

    // Inspection & safe teardown must remain functional.
    const bool inspect_ok = model->is_unusable() && (model->n_vocab() == 64u) && state_preserved_ok;
    model.reset();
    peer.reset();

    if (!(live_swap_fail_ok && pre_controls_ok && mixed_ok && pre_coherent &&
          m_pre.non_fin == 0 && m_pre.max_abs < 1e-4 && m_pre.rel_l2 < 1e-4 &&
          quarantined && all_gated_refused && zero_submissions_ok && inspect_ok)) {
        std::printf("    [5l-1 summary diag] swap=%d ctrl=%d mix=%d pre=%d nf=%d max=%.3e l2=%.3e q=%d ref=%d zsub=%d insp=%d\n",
                    live_swap_fail_ok ? 1 : 0, pre_controls_ok ? 1 : 0, mixed_ok ? 1 : 0, pre_coherent ? 1 : 0,
                    m_pre.non_fin, m_pre.max_abs, m_pre.rel_l2, quarantined ? 1 : 0,
                    all_gated_refused ? 1 : 0, zero_submissions_ok ? 1 : 0, inspect_ok ? 1 : 0);
    }
    check(live_swap_fail_ok && pre_controls_ok && mixed_ok && pre_coherent &&
              m_pre.non_fin == 0 && m_pre.max_abs < 1e-4 && m_pre.rel_l2 < 1e-4 &&
              quarantined && all_gated_refused && zero_submissions_ok && inspect_ok,
          "P0.4 Production gpu_model: live swap failure, valid controls, quarantine reason & ZERO backend submissions across all gated entries");
}

// -----------------------------------------------------------------------------
// 5l-2: Real 2-device production gpu_model Hy4 helper spill + public reset_expert_pool_cold()
//       (NO manual helper rebuild!), actual 3-tensor device address readback, warmed graph replay,
//       plus fault-injected initial sync failure & XOR-preserving address-swap readback quarantine.
// -----------------------------------------------------------------------------
void run_production_two_device_hy4_test(q4_dev_ops & ops, int d_lead, int d_helper) {
    using namespace maya::exec;
    using maya::e2e::gpu_model;
    std::printf("\n=== Production 2-Device gpu_model Hy4 Helper Spill, Public Reset & Fault Quarantine (lead=%d, helper=%d) ===\n",
                d_lead, d_helper);
    ScopedTempDir tmp("maya_fix4_prod_2g");
    const std::string gguf_path = tmp.file("tiny_hy4_2g.gguf");
    write_tiny_hy4_gguf(gguf_path);

    auto src   = maya::loader::gguf_source::open(gguf_path);
    auto files = maya::loader::make_model_files(*src);
    static const auto reg = maya::loader::builtin_registry({});
    maya_file_view view{};
    view.struct_size = sizeof view; view.format = "gguf"; view.architecture = src->architecture().c_str();
    auto mod  = reg.select(view);
    auto inst = maya::loader::create(mod, nullptr, &files->files);
    auto geom = maya::loader::read_geometry(*src);
    maya::loader::role_binder binder(*src, files->files.n_layer);
    if (binder.bind(mod, inst.get(), geom) != 0) {
        check(false, "P0.4/F0.1 2-device production binder failed");
        return;
    }

    const uint32_t prompt[4] = {1u, 5u, 12u, 3u};
    const uint32_t tok_dec   = 7u;

    // 1) Ordinary single-GPU reference on d_lead (100% VRAM resident, no helper).
    std::vector<float> ref_pf, ref_dec;
    {
        ScopedEnvVar env_all("MAYA_Q4_GPU_EXPERTS_VRAM", nullptr);
        auto mref = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, ops, d_lead, false);
        mref->set_graph_capture(false);
        mref->preload_weights(16u);
        ref_pf  = mref->forward(prompt, 4u);
        ref_dec = mref->forward(&tok_dec, 1u);
    }

    auto verify_prod_tables = [&](const gpu_model & m, uint32_t & out_cold,
                                  std::vector<const uint8_t *> lead_out[3],
                                  std::vector<const uint8_t *> hlp_out[3]) -> bool {
        if (!m.hy4_expert_helper_active() || m.hy4_expert_helper_group_count() != 1u) return false;
        gpu_model::hy4_helper_group_tables tbl{};
        if (!m.hy4_expert_helper_group_tables_info(0u, tbl) || tbl.n_expert == 0u) return false;
        out_cold = tbl.cold_count;
        q4_launch ll{d_lead, q4_queue_compute, {}};
        q4_launch lh{d_helper, q4_queue_compute, {}};
        for (uint32_t ti = 0; ti < 3; ++ti) {
            lead_out[ti].assign(tbl.n_expert, nullptr);
            hlp_out[ti].assign(tbl.n_expert, nullptr);
            if (tbl.lead_d_ptrs[ti] != nullptr) {
                ops.copy(ll, lead_out[ti].data(), tbl.lead_d_ptrs[ti], (size_t) tbl.n_expert * sizeof(const uint8_t *));
            } else if (tbl.lead_contig[ti] != nullptr) {
                for (uint32_t e = 0; e < tbl.n_expert; ++e) {
                    lead_out[ti][e] = tbl.lead_contig[ti] + (uint64_t) e * tbl.lead_stride[ti];
                }
            }
            if (tbl.helper_d_ptrs[ti] != nullptr) {
                ops.copy(lh, hlp_out[ti].data(), tbl.helper_d_ptrs[ti], (size_t) tbl.n_expert * sizeof(const uint8_t *));
            }
        }
        ops.sync(ll);
        ops.sync(lh);
        uint32_t obs_cold = 0u;
        for (uint32_t e = 0; e < tbl.n_expert; ++e) {
            const bool h0 = (hlp_out[0][e] != nullptr);
            if (h0) ++obs_cold;
            for (uint32_t ti = 0; ti < 3; ++ti) {
                const bool on_l = (lead_out[ti][e] != nullptr);
                const bool on_h = (hlp_out[ti][e] != nullptr);
                if (on_l == on_h) return false;  // strict 3-tensor XOR!
                if (on_h != h0)   return false;  // consistent ownership across gate/up/down!
                // Independent per-expert address reconciliation against policy/slab expected pointers!
                if (tbl.expected_lead_ptrs[ti].size() != tbl.n_expert ||
                    tbl.expected_helper_ptrs[ti].size() != tbl.n_expert) return false;
                if (lead_out[ti][e] != tbl.expected_lead_ptrs[ti][e])   return false;
                if (hlp_out[ti][e]  != tbl.expected_helper_ptrs[ti][e]) return false;
            }
        }
        return obs_cold == tbl.cold_count && obs_cold > 0u && obs_cold <= tbl.n_expert;
    };

    // 2) Production gpu_model with Hy4 helper + warmed graph replay verification + spill + PUBLIC reset_expert_pool_cold()!
    FaultInjectingDevOps fops(ops);
    fops.force_discrete_dev = d_lead;
    ScopedEnvVar env_half("MAYA_Q4_GPU_EXPERTS_VRAM", "50");

    auto model = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops, d_lead, false);
    model->set_hy4_expert_helper_device(d_helper);
    model->set_graph_capture(true);
    model->preload_weights(16u);
    const std::string dfly_path = tmp.file("tiny_dfly2.gguf");
    write_tiny_dfly2_gguf(dfly_path);
    model->attach_dfly2(dfly_path);

    uint32_t cold0 = 0u, cold1 = 0u, cold2 = 0u;
    std::vector<const uint8_t *> lp0[3], hp0[3], lp1[3], hp1[3], lp2[3], hp2[3];
    const bool tbl0_ok = verify_prod_tables(*model, cold0, lp0, hp0) && (cold0 < 8u);

    const std::vector<float> pf0  = model->forward(prompt, 4u);
    const std::vector<float> dec0 = model->forward(&tok_dec, 1u);
    const uint32_t tok_w1 = 9u, tok_w2 = 11u;
    (void) model->forward(&tok_w1, 1u);
    (void) model->forward(&tok_w2, 1u);
    const bool graph_replay_ok = !fops.info(d_lead).graphs || (model->stats().graph_replays > 0u);
    const Metrics mpf0 = compare(pf0, ref_pf, (size_t) model->n_vocab()), mdec0 = compare(dec0, ref_dec, (size_t) model->n_vocab());
    const bool run0_ok = (mpf0.non_fin == 0 && mpf0.cos > 0.999 && mpf0.rel_l2 < 1e-2 && mpf0.max_abs < 5e-2 &&
                          mdec0.non_fin == 0 && mdec0.cos > 0.999 && mdec0.rel_l2 < 1e-2 && mdec0.max_abs < 5e-2);

    // Real partial spill via public check_late_vram_alloc -> actual 3-tensor addresses & cold count change!
    const q4_dev_info ldi = fops.info(d_lead);
    const uint64_t rfloor = model->vram_budget_breakdown().effective_reserve_bytes;
    const uint64_t spill_req = (ldi.mem_free > rfloor ? (ldi.mem_free - rfloor) : 0ull) + 4096ull;
    const auto dec_sp = model->check_late_vram_alloc(spill_req, LateAllocKind::KvGrow, false);
    const bool tbl1_ok = dec_sp.spilled_experts && verify_prod_tables(*model, cold1, lp1, hp1) && (cold1 > cold0);

    model->reset();
    const std::vector<float> pf1  = model->forward(prompt, 4u);
    const std::vector<float> dec1 = model->forward(&tok_dec, 1u);
    const Metrics mpf1 = compare(pf1, ref_pf, (size_t) model->n_vocab()), mdec1 = compare(dec1, ref_dec, (size_t) model->n_vocab());
    const bool run1_ok = (mpf1.non_fin == 0 && mpf1.cos > 0.999 && mpf1.rel_l2 < 1e-2 && mpf1.max_abs < 5e-2 &&
                          mdec1.non_fin == 0 && mdec1.cos > 0.999 && mdec1.rel_l2 < 1e-2 && mdec1.max_abs < 5e-2);

    // Real PUBLIC reset_expert_pool_cold() (NO manual helper rebuild!): restores initial cold count & 1x parity!
    // N1.5: Start from an ACTIVE populated DFly2 snapshot (df_snap0.active && snap_p0 >= 0 && snap_T > 0)
    // and assert reset_expert_pool_cold() invalidates it (snap_p0 == -1 && snap_T == 0 && invalidations incremented)!
    const auto df_snap0 = model->dfly2_snap();
    model->reset_expert_pool_cold();
    const auto df_snap1 = model->dfly2_snap();
    const bool df_snap_ok = df_snap0.active && (df_snap0.snap_p0 >= 0) && (df_snap0.snap_T > 0u) &&
                            df_snap1.active && (df_snap1.snap_p0 < 0) && (df_snap1.snap_T == 0u) &&
                            (df_snap1.snap_invalidations > df_snap0.snap_invalidations);
    const bool tbl2_ok = verify_prod_tables(*model, cold2, lp2, hp2) && (cold2 == cold0) && df_snap_ok;

    model->reset();
    const uint64_t replays_before_reset = model->stats().graph_replays;
    const std::vector<float> pf2  = model->forward(prompt, 4u);
    const std::vector<float> dec2 = model->forward(&tok_dec, 1u);
    (void) model->forward(&tok_w1, 1u);
    (void) model->forward(&tok_w2, 1u);
    const bool post_reset_replay_ok = !fops.info(d_lead).graphs || (model->stats().graph_replays > replays_before_reset);
    const Metrics mpf2 = compare(pf2, ref_pf, (size_t) model->n_vocab()), mdec2 = compare(dec2, ref_dec, (size_t) model->n_vocab());
    const bool run2_ok = post_reset_replay_ok &&
                         (mpf2.non_fin == 0 && mpf2.cos > 0.999 && mpf2.rel_l2 < 1e-2 && mpf2.max_abs < 5e-2 &&
                          mdec2.non_fin == 0 && mdec2.cos > 0.999 && mdec2.rel_l2 < 1e-2 && mdec2.max_abs < 5e-2);

    // 3) Fault-injection A: helper sync failure during public reset_expert_pool_cold() MUST quarantine!
    (void) model->check_late_vram_alloc(spill_req, LateAllocKind::KvGrow, false);
    fops.fail_next_sync_dev = d_helper;
    bool sync_fail_threw = false;
    try {
        model->reset_expert_pool_cold();
    } catch (...) {
        sync_fail_threw = true;
    }
    fops.fail_next_sync_dev = -1;
    bool post_sync_refused = false;
    try { (void) model->forward(prompt, 4u); } catch (...) { post_sync_refused = true; }
    const bool sync_quar_ok = sync_fail_threw && model->is_unusable() && post_sync_refused;
    model.reset();

    // 3b) Fault-injection A2 (P1.9): live scratch growth lead-wait failure AFTER helper fill succeeds MUST quarantine!
    bool grow_lead_wait_ok = true;
    {
        FaultInjectingDevOps gops(ops);
        gops.force_discrete_dev = d_lead;
        auto mgrow = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, gops, d_lead, false);
        mgrow->set_hy4_expert_helper_device(d_helper);
        mgrow->preload_weights(8u);
        // First 4-token forward fits within initial cap_t=8; next 16-token prompt triggers ensure_hy4_helper_scratch(16)!
        (void) mgrow->forward(prompt, 4u);
        mgrow->reset();
        gops.arm_sync_fail_on_fill_dev = d_helper;
        gops.arm_sync_fail_target_dev  = d_lead;
        const uint32_t prompt16[16] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u, 13u, 14u, 15u, 16u};
        bool grow_threw = false;
        try {
            (void) mgrow->forward(prompt16, 16u);
        } catch (...) {
            grow_threw = true;
        }
        gops.arm_sync_fail_on_fill_dev = -1;
        gops.fail_next_sync_dev        = -1;
        const uint64_t s0 = gops.submissions.load(std::memory_order_relaxed);
        bool after_grow_refused = false;
        try { (void) mgrow->forward(prompt, 4u); } catch (...) { after_grow_refused = true; }
        const uint64_t s1 = gops.submissions.load(std::memory_order_relaxed);
        if (!grow_threw || !mgrow->is_unusable() || !after_grow_refused || s1 != s0) {
            grow_lead_wait_ok = false;
        }
        mgrow.reset();
    }

    // 3c) Fault-injection A3 (P1.9 / N1.5):
    //     fkind=0: lead-queue sync failure during reset_expert_pool_cold() (lead attempt>0/success==0, helper success>0)
    //     fkind=1: pre-submission return copy_peer failure (#1)
    //     fkind=2: post-submission return copy_peer completion-event failure (forwards copy_peer #1 FIRST, then throws!)
    //     MUST drain BOTH d_lead and d_helper (checking attempt vs success separately) and quarantine!
    bool lead_and_peer_fail_ok = true;
    for (int fkind = 0; fkind < 3; ++fkind) {
        FaultInjectingDevOps lops(ops);
        lops.force_discrete_dev = d_lead;
        auto mlf = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, lops, d_lead, false);
        mlf->set_hy4_expert_helper_device(d_helper);
        mlf->preload_weights(16u);
        bool threw = false;
        if (fkind == 0) {
            (void) mlf->check_late_vram_alloc(spill_req, LateAllocKind::KvGrow, false);
            lops.reset_sync_counts();
            lops.fail_next_sync_dev = d_lead;
            try { mlf->reset_expert_pool_cold(); } catch (...) { threw = true; }
            lops.fail_next_sync_dev = -1;
        } else if (fkind == 1) {
            lops.reset_sync_counts();
            lops.fail_copy_peer_countdown = 1;
            try { (void) mlf->forward(prompt, 4u); } catch (...) { threw = true; }
            lops.fail_copy_peer_countdown = -1;
        } else {
            // Post-submission completion-event failure on return copy_peer (#1): copy_peer executes first, then throws!
            lops.reset_sync_counts();
            lops.fail_copy_peer_after_submit_countdown = 1;
            try { (void) mlf->forward(prompt, 4u); } catch (...) { threw = true; }
            lops.fail_copy_peer_after_submit_countdown = -1;
        }
        const uint64_t sal = lops.sync_attempts_by_dev[d_lead].load(std::memory_order_relaxed);
        const uint64_t ssl = lops.sync_successes_by_dev[d_lead].load(std::memory_order_relaxed);
        const uint64_t sah = lops.sync_attempts_by_dev[d_helper].load(std::memory_order_relaxed);
        const uint64_t ssh = lops.sync_successes_by_dev[d_helper].load(std::memory_order_relaxed);
        const bool sync_ok = (fkind == 0)
                                 ? (sal > 0u && sah > 0u && ssh > 0u)
                                 : (sal > 0u && ssl > 0u && sah > 0u && ssh > 0u);
        if (!threw || !mlf->is_unusable() || !sync_ok) {
            std::printf("    [5l-2 lpF diag] fkind=%d threw=%d unusable=%d lead=(%llu/%llu) helper=(%llu/%llu)\n",
                        fkind, threw ? 1 : 0, mlf->is_unusable() ? 1 : 0,
                        (unsigned long long) ssl, (unsigned long long) sal,
                        (unsigned long long) ssh, (unsigned long long) sah);
            lead_and_peer_fail_ok = false;
        }
        mlf.reset();
    }

    // 3d) P1.9 / N1.5: global_live_allocs() strict live_mid > live_base + EXACT return to live_base across:
    //     (1) accepted deferred adoption on teardown sync failure;
    //     (2) declined adopt_deferred_release -> retained on surviving ops -> EXACT return to live_base on teardown;
    //     (3) Client without optional adopt_deferred_release (>64 live allocs when pending==0 AND public sync refusal);
    //     (4) direct native adopt_deferred_release with wrong-kind rejection and failed native free!
    bool deferred_alloc_reclaim_ok = true;
    if (const maya_backend_ops_v1 * tbl_def = maya_gpu_ops_v1()) {
        const uint64_t live_base = gpu_model::global_live_allocs();
        try {
            ScopedEnvVar e_all("MAYA_Q4_GPU_EXPERTS_VRAM", nullptr);
            q4::gpu_backend_options def_opts{};
            def_opts.devices = {ops.info(d_lead).index};
            std::unique_ptr<q4_dev_ops> iso_base = q4::open_backend(tbl_def, def_opts);
            FaultInjectingDevOps iso_fops(*iso_base);
            {
                auto mdef = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, iso_fops, 0, false);
                mdef->set_graph_capture(true);
                mdef->preload_weights(16u);
                std::vector<float> all_l;
                mdef->forward_all(prompt, 3u, /*verify_window=*/true, &all_l, nullptr);
                // Fail teardown sync so d_verify_state_ & h_verify_state_ are deferred (never freed live)!
                iso_fops.fail_next_sync_dev = 0;
                mdef.reset();
                iso_fops.fail_next_sync_dev = -1;
            }
            // STRICT live_mid > live_base: deferred verify buffers MUST still be live while iso_base is open!
            const uint64_t live_mid = gpu_model::global_live_allocs();
            if (!(live_mid > live_base)) deferred_alloc_reclaim_ok = false;
            iso_base.reset();  // clean backend teardown drains queues, frees deferred buffers & decrements global_live_allocs!
            const uint64_t live_end = gpu_model::global_live_allocs();
            if (live_end != live_base) {
                std::printf("    [5l-2 diag] global_live_allocs base=%" PRIu64 " mid=%" PRIu64 " end=%" PRIu64 "\n",
                            live_base, live_mid, live_end);
                deferred_alloc_reclaim_ok = false;
            }

            // (2) P1.9: Failed adopt_deferred_release MUST NOT decrement global_live_allocs prematurely,
            //     MUST retain retryable records on surviving iso_fops_na across mna.reset(), AND MUST return
            //     EXACTLY to live_base once iso_fops_na + iso_fail tear down!
            {
                std::unique_ptr<q4_dev_ops> iso_fail = q4::open_backend(tbl_def, def_opts);
                uint64_t live_na = 0u;
                size_t retained_na = 0u;
                {
                    FaultInjectingDevOps iso_fops_na(*iso_fail);
                    iso_fops_na.fail_adopt_deferred = true;
                    {
                        auto mna = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, iso_fops_na, 0, false);
                        mna->preload_weights(16u);
                        std::vector<float> all_l;
                        mna->forward_all(prompt, 3u, /*verify_window=*/true, &all_l, nullptr);
                        iso_fops_na.fail_next_sync_dev = 0;
                        mna.reset();
                        iso_fops_na.fail_next_sync_dev = -1;
                    }
                    live_na = gpu_model::global_live_allocs();
                    retained_na = iso_fops_na.retained_unadopted_count();
                }  // ~FaultInjectingDevOps retries retained records into iso_fail!
                iso_fail.reset();
                const uint64_t live_na_end = gpu_model::global_live_allocs();
                if (!(live_na > live_base) || retained_na == 0u || live_na_end != live_base) {
                    std::printf("    [5l-2 declined-adopt diag] base=%" PRIu64 " na=%" PRIu64 " ret=%zu end=%" PRIu64 "\n",
                                live_base, live_na, retained_na, live_na_end);
                    deferred_alloc_reclaim_ok = false;
                }
            }

            // (3) P1.9 / N1.5: Client with adopt_deferred_release == nullptr:
            //     (3a) Healthy Client: >64 live allocs when pending==0, wrong-kind/wrong-dev/unknown-ptr rejection,
            //          duplicate adopt_deferred_release deduplication (cb == N_LIVE, NOT N_LIVE+1), and clean drain!
            //     (3b) Undrained / quarantined Client (public sync refusal -> native destroy cannot prove drain):
            //          Client::~Client() MUST NOT invoke unverified callbacks (cb == 0)!
            {
                static const maya_backend_ops_v1 * g_cli_real_tbl = nullptr;
                static std::atomic<bool>           g_cli_fail_sync{false};
                static std::atomic<int>            g_cli_local_cb{0};
                g_cli_real_tbl = tbl_def;
                g_cli_fail_sync.store(false, std::memory_order_relaxed);
                g_cli_local_cb.store(0, std::memory_order_relaxed);
                maya_backend_ops_v1 tbl_noadopt = *tbl_def;
                tbl_noadopt.adopt_deferred_release = nullptr;
                tbl_noadopt.sync = [](void * ctx, const q4_launch * l) -> maya_backend_error {
                    if (g_cli_fail_sync.load(std::memory_order_relaxed)) {
                        return "injected public sync refusal";
                    }
                    return g_cli_real_tbl->sync(ctx, l);
                };
                constexpr int N_LIVE = 80;
                auto bump_cb = [](void *) noexcept { g_cli_local_cb.fetch_add(1, std::memory_order_relaxed); };

                // (3a) Healthy drain + ownership validation + duplicate adopt deduplication
                {
                    std::unique_ptr<q4_dev_ops> iso_noa = q4::open_backend(&tbl_noadopt, def_opts);
                    std::vector<void *> live_ps(N_LIVE, nullptr);
                    bool all_adopted = true;
                    for (int i = 0; i < N_LIVE; ++i) {
                        live_ps[i] = iso_noa->alloc(0, 256u, q4_mem::device);
                    }
                    const bool rej_wrong_kind = !iso_noa->adopt_deferred_release(0, live_ps[0], q4_mem::host_pinned, bump_cb, nullptr);
                    const bool rej_wrong_dev  = !iso_noa->adopt_deferred_release(99, live_ps[0], q4_mem::device, bump_cb, nullptr);
                    const bool rej_unknown    = !iso_noa->adopt_deferred_release(
                        0, reinterpret_cast<void *>(uintptr_t(0x1234)), q4_mem::device, bump_cb, nullptr);
                    for (int i = 0; i < N_LIVE; ++i) {
                        if (!iso_noa->adopt_deferred_release(0, live_ps[i], q4_mem::device, bump_cb, nullptr)) {
                            all_adopted = false;
                        }
                    }
                    // Duplicate adopt of already-adopted pointer MUST deduplicate (same dev/kind returns true,
                    // wrong kind returns false, and callback STILL runs only ONCE per allocation!).
                    const bool dup_same_ok  = iso_noa->adopt_deferred_release(0, live_ps[0], q4_mem::device, bump_cb, nullptr);
                    const bool dup_wrong_k  = !iso_noa->adopt_deferred_release(0, live_ps[0], q4_mem::host_pinned, bump_cb, nullptr);
                    iso_noa.reset();  // healthy drain: sync succeeds, release_checked frees all 80 -> cb == 80!
                    const int cb_healthy = g_cli_local_cb.load(std::memory_order_relaxed);
                    if (!all_adopted || !rej_wrong_kind || !rej_wrong_dev || !rej_unknown ||
                        !dup_same_ok || !dup_wrong_k || cb_healthy != N_LIVE) {
                        std::printf("    [5l-2 cli no-adopt 3a diag] all=%d rk=%d rd=%d ru=%d ds=%d dw=%d cb=%d/%d\n",
                                    all_adopted ? 1 : 0, rej_wrong_kind ? 1 : 0, rej_wrong_dev ? 1 : 0,
                                    rej_unknown ? 1 : 0, dup_same_ok ? 1 : 0, dup_wrong_k ? 1 : 0, cb_healthy, N_LIVE);
                        deferred_alloc_reclaim_ok = false;
                    }
                }

                // (3b) Undrained / quarantined teardown: public sync refused -> Client::~Client() MUST NOT
                //      invoke unverified callbacks after void api.destroy(ctx) -> cb == 0!
                {
                    g_cli_local_cb.store(0, std::memory_order_relaxed);
                    g_cli_fail_sync.store(false, std::memory_order_relaxed);
                    std::unique_ptr<q4_dev_ops> iso_undr = q4::open_backend(&tbl_noadopt, def_opts);
                    std::vector<void *> live_ps(N_LIVE, nullptr);
                    bool all_adopted = true;
                    for (int i = 0; i < N_LIVE; ++i) {
                        live_ps[i] = iso_undr->alloc(0, 256u, q4_mem::device);
                    }
                    for (int i = 0; i < N_LIVE; ++i) {
                        if (!iso_undr->adopt_deferred_release(0, live_ps[i], q4_mem::device, bump_cb, nullptr)) {
                            all_adopted = false;
                        }
                    }
                    g_cli_fail_sync.store(true, std::memory_order_relaxed);
                    iso_undr.reset();  // sync fails -> pre-destroy drain fails -> MUST NOT fire cb!
                    g_cli_fail_sync.store(false, std::memory_order_relaxed);
                    const int cb_undrained = g_cli_local_cb.load(std::memory_order_relaxed);
                    if (!all_adopted || cb_undrained != 0) {
                        std::printf("    [5l-2 cli no-adopt 3b diag] all=%d cb=%d (expected 0)\n",
                                    all_adopted ? 1 : 0, cb_undrained);
                        deferred_alloc_reclaim_ok = false;
                    }
                }
            }

            // (4) Client adopt_deferred_release direct test (wrong-kind rejection + failed native free + baseline):
            static std::atomic<int> g_cli_def_cb{0};
            g_cli_def_cb.store(0, std::memory_order_relaxed);
            std::unique_ptr<q4_dev_ops> iso_cli = q4::open_backend(tbl_def, def_opts);
            void * dp_cli = iso_cli->alloc(0, 256u, q4_mem::device);
            q4_release_outcome r_cli_fail{};
            {
                ScopedEnvVar ecf("MAYA_TEST_Q4G_FREE_FAIL", "1");
                r_cli_fail = iso_cli->release_checked(0, dp_cli, q4_mem::device, nullptr);
            }
            const bool bad_kind_rej = !iso_cli->adopt_deferred_release(
                0, dp_cli, q4_mem::host_pinned, [](void *) noexcept { g_cli_def_cb.fetch_add(1); }, nullptr);
            const bool good_adopt = iso_cli->adopt_deferred_release(
                0, dp_cli, q4_mem::device, [](void *) noexcept { g_cli_def_cb.fetch_add(1); }, nullptr);
            const int cb_pre = g_cli_def_cb.load(std::memory_order_relaxed);
            iso_cli.reset();
            const int cb_post = g_cli_def_cb.load(std::memory_order_relaxed);
            if (r_cli_fail.freed || !r_cli_fail.had_error || !bad_kind_rej || !good_adopt ||
                cb_pre != 0 || cb_post != 1 || gpu_model::global_live_allocs() != live_base) {
                std::printf("    [5l-2 cli def diag] ff=(%d,%d) badk=%d ok=%d cb0=%d cb1=%d live=%" PRIu64 "/%" PRIu64 "\n",
                            r_cli_fail.freed ? 1 : 0, r_cli_fail.had_error ? 1 : 0,
                            bad_kind_rej ? 1 : 0, good_adopt ? 1 : 0, cb_pre, cb_post,
                            gpu_model::global_live_allocs(), live_base);
                deferred_alloc_reclaim_ok = false;
            }
        } catch (...) {
            deferred_alloc_reclaim_ok = false;
        }
    }

    // 3d-2) F5.1.1: Overlapping & concurrent-thread captures on a shared 2-device Client,
    //       including wrong-device graph_launch rejection AND one-rank failure leaving the other rank intact!
    bool f511_concurrent_cap_ok = true;
    if (const maya_backend_ops_v1 * tbl_cc = maya_gpu_ops_v1()) {
        try {
            q4::gpu_backend_options cc_opts{};
            cc_opts.devices = {ops.info(d_lead).index, ops.info(d_helper).index};
            std::unique_ptr<q4_dev_ops> cc = q4::open_backend(tbl_cc, cc_opts);
            if (cc->n_devices() >= 2 && cc->info(0).graphs && cc->info(1).graphs) {
                cc->reserve_fitq(0, 1u << 18);
                cc->reserve_fitq(1, 1u << 18);
                void * b0 = cc->alloc(0, 256u, q4_mem::device);
                void * b1 = cc->alloc(1, 256u, q4_mem::device);
                q4_launch l0{0, q4_queue_compute, {}};
                q4_launch l1{1, q4_queue_compute, {}};

                // (1) Interleaved overlapping capture on shared Client: begin(0) -> begin(1) -> end(1) -> end(0)!
                cc->graph_begin(l0);
                cc->graph_begin(l1);
                cc->fill(l0, b0, 1, 256u);
                cc->fill(l1, b1, 2, 256u);
                const int g1 = cc->graph_end(l1);
                const int g0 = cc->graph_end(l0);
                cc->graph_launch(l0, g0);
                cc->graph_launch(l1, g1);
                cc->sync(l0);
                cc->sync(l1);
                // Wrong-device graph launch MUST throw!
                bool wrong_dev_threw = false;
                try { cc->graph_launch(l1, g0); } catch (...) { wrong_dev_threw = true; }
                if (!wrong_dev_threw) f511_concurrent_cap_ok = false;
                cc->graph_free(g0);
                cc->graph_free(g1);

                // (2) Two concurrent std::threads capturing & launching on rank 0 and rank 1 simultaneously!
                std::atomic<bool> th_ok{true};
                auto worker = [&](int r, void * buf) {
                    try {
                        q4_launch lr{r, q4_queue_compute, {}};
                        for (int it = 0; it < 4; ++it) {
                            cc->graph_begin(lr);
                            cc->fill(lr, buf, r + it, 256u);
                            const int g = cc->graph_end(lr);
                            cc->graph_launch(lr, g);
                            cc->sync(lr);
                            cc->graph_free(g);
                        }
                    } catch (...) {
                        th_ok.store(false, std::memory_order_relaxed);
                    }
                };
                std::thread t0(worker, 0, b0);
                std::thread t1(worker, 1, b1);
                t0.join();
                t1.join();
                if (!th_ok.load(std::memory_order_relaxed)) f511_concurrent_cap_ok = false;

                // (3) Overlapping capture with ONE-RANK failure on a wrapped Client (without calling hipMalloc during
                //     stream capture): begin(0) -> begin(1) -> bump dev 1 reported scratch generation -> end(1)
                //     throws AND frees rank 1's newly created native graph, while rank 0 ends cleanly & replays!
                {
                    static const maya_backend_ops_v1 * g_cc_real = nullptr;
                    static std::atomic<uint64_t>       g_cc_d1_bump{0};
                    static std::atomic<int>            g_cc_gfree_cnt{0};
                    g_cc_real = tbl_cc;
                    g_cc_d1_bump.store(0u, std::memory_order_relaxed);
                    g_cc_gfree_cnt.store(0, std::memory_order_relaxed);
                    maya_backend_ops_v1 w_cc = *tbl_cc;
                    w_cc.graph_scratch_generation = [](void * ctx, int32_t d, uint64_t * out) -> maya_backend_error {
                        maya_backend_error e = g_cc_real->graph_scratch_generation(ctx, d, out);
                        if (!e && d == 1 && out != nullptr) *out += g_cc_d1_bump.load(std::memory_order_relaxed);
                        return e;
                    };
                    w_cc.graph_free = [](void * ctx, int32_t g) -> maya_backend_error {
                        g_cc_gfree_cnt.fetch_add(1, std::memory_order_relaxed);
                        return g_cc_real->graph_free(ctx, g);
                    };
                    std::unique_ptr<q4_dev_ops> cc_w = q4::open_backend(&w_cc, cc_opts);
                    void * wb0 = cc_w->alloc(0, 256u, q4_mem::device);
                    void * wb1 = cc_w->alloc(1, 256u, q4_mem::device);
                    cc_w->graph_begin(l0);
                    cc_w->graph_begin(l1);
                    cc_w->fill(l0, wb0, 3, 256u);
                    cc_w->fill(l1, wb1, 4, 256u);
                    g_cc_d1_bump.store(1u, std::memory_order_relaxed);
                    bool r1_failed = false;
                    try { (void) cc_w->graph_end(l1); } catch (...) { r1_failed = true; }
                    const int freed_on_r1_err = g_cc_gfree_cnt.load(std::memory_order_relaxed);
                    const int g0_ok = cc_w->graph_end(l0);
                    cc_w->graph_launch(l0, g0_ok);
                    cc_w->sync(l0);
                    cc_w->graph_free(g0_ok);
                    cc_w->release(0, wb0, q4_mem::device);
                    cc_w->release(1, wb1, q4_mem::device);
                    if (!r1_failed || freed_on_r1_err != 1) {
                        std::printf("    [5l-2 F5.1.1 diag] r1_failed=%d freed=%d\n", r1_failed ? 1 : 0, freed_on_r1_err);
                        f511_concurrent_cap_ok = false;
                    }
                }

                cc->release(0, b0, q4_mem::device);
                cc->release(1, b1, q4_mem::device);
            }
        } catch (const std::exception & ex) {
            std::printf("    [5l-2 F5.1.1 diag] %s\n", ex.what());
            f511_concurrent_cap_ok = false;
        } catch (...) {
            f511_concurrent_cap_ok = false;
        }
    }

    // 3e) Module-level mixed selection + real non-trivial window_keep (seq_len 6 -> 5) +
    //     P0.4 multi-stage module_backend quarantine check on seq_write, rp_read, and select_model_slot!
    bool module_mixed_ok = true;
    if (const maya_backend_ops_v1 * tbl_mod = maya_gpu_ops_v1()) {
        try {
            // (1) Single-GPU module_backend verifying real non-trivial window_keep (6 -> 5)!
            {
                module_backend_options m1{};
                m1.model_path   = gguf_path;
                m1.backend_name = ops.info(d_lead).backend;
                m1.gpu_ops      = tbl_mod;
                m1.device_index = ops.info(d_lead).index;
                m1.repeatable   = false;
                m1.n_ctx        = 64;
                m1.n_seq_max    = 2;
                auto mb1 = make_module_backend(m1);
                const int32_t s0 = mb1->seq_new();
                const int32_t p_toks[4] = {1, 5, 12, 3};
                q4::seq_input sin{}; sin.n = 4; sin.tokens = p_toks;
                std::vector<float> l1_out;
                q4::append_options aopt{}; aopt.logits = q4::logits_mode::last; aopt.logits_out = &l1_out;
                (void) mb1->append(s0, sin, aopt);
                const int32_t v_toks[2] = {7, 9};
                q4::seq_input vin{}; vin.n = 2; vin.tokens = v_toks;
                std::vector<float> v_logits;
                q4::append_options vopt{};
                vopt.logits = q4::logits_mode::all; vopt.logits_out = &v_logits; vopt.verify_window = true;
                (void) mb1->append(s0, vin, vopt);
                const int64_t len_before_wk = mb1->seq_len(s0);
                mb1->window_keep(s0, 5);
                const int64_t len_after_wk = mb1->seq_len(s0);
                if (len_before_wk != 6 || len_after_wk != 5) module_mixed_ok = false;
                mb1->seq_free(s0);
            }

            // (2) 2-GPU module_backend parity + steering + seq_clear!
            std::vector<uint8_t> valid_rp_blob;
            {
                module_backend_options mopt{};
                mopt.model_path   = gguf_path;
                mopt.backend_name = ops.info(d_lead).backend;
                mopt.gpu_ops      = tbl_mod;
                mopt.devices      = {ops.info(d_lead).index, ops.info(d_helper).index};
                mopt.repeatable   = false;
                mopt.n_ctx        = 64;
                mopt.n_seq_max    = 2;
                loaded_module_info lmi{};
                auto mb = make_module_backend(mopt, &lmi);
                const int32_t seq0 = mb->seq_new();
                const int32_t p_toks[4] = {1, 5, 12, 3};
                q4::seq_input sin{}; sin.n = 4; sin.tokens = p_toks;
                std::vector<float> mod_logits;
                q4::append_options aopt{}; aopt.logits = q4::logits_mode::last; aopt.logits_out = &mod_logits;
                (void) mb->append(seq0, sin, aopt);
                const Metrics mmod = compare(mod_logits, ref_pf, 64u);
                if (mmod.non_fin != 0 || mmod.rel_l2 > 2e-2 || mmod.max_abs > 1e-1) {
                    std::printf("    [5l-2 modMix diag] non_fin=%d rel_l2=%.4e max_abs=%.4e\n",
                                mmod.non_fin, mmod.rel_l2, mmod.max_abs);
                    module_mixed_ok = false;
                }
                q4::steer_table st_m{};
                st_m.kind = q4::steer_kind::control_vector; st_m.n_embd = (int32_t) geom.n_embd; st_m.add = true;
                st_m.dir.assign((size_t) files->files.n_layer * (size_t) geom.n_embd, 0.0f);
                st_m.scale.assign((size_t) files->files.n_layer, 0.0f);
                mb->set_steer(st_m);
                mb->seq_clear(seq0);
                mb->seq_free(seq0);
            }

            // (3) P0.4: Multi-stage (2-GPU layer_counts={1,1}) module_backend quarantine check:
            //     capture valid rp_write blob when healthy, quarantine stage 1 via Disk-tier table-upload copy
            //     failure, then verify seq_write, rp_read, and multi-stage select_model_slot (seq_clear/seq_new)
            //     ALL throw quarantine errors with ZERO backend submissions!
            {
                static const maya_backend_ops_v1 * g_real_tbl = nullptr;
                static std::atomic<bool>           g_fail_tbl_upload{false};
                static std::atomic<uint64_t>       g_mod_subs{0};
                g_real_tbl = tbl_mod;
                g_fail_tbl_upload.store(false, std::memory_order_relaxed);
                g_mod_subs.store(0, std::memory_order_relaxed);

                maya_backend_ops_v1 wrap_tbl = *tbl_mod;
                wrap_tbl.copy = [](void * ctx, const q4_launch * l, void * dst, const void * src,
                                   size_t n) -> maya_backend_error {
                    g_mod_subs.fetch_add(1u, std::memory_order_relaxed);
                    if (g_fail_tbl_upload.load(std::memory_order_relaxed) &&
                        l != nullptr && l->queue == q4_queue_copy && l->dev == 1 &&
                        n == 8u * sizeof(const uint8_t *)) {
                        return "injected stage1 table upload copy error";
                    }
                    return g_real_tbl->copy(ctx, l, dst, src, n);
                };
                wrap_tbl.sync = [](void * ctx, const q4_launch * l) -> maya_backend_error {
                    g_mod_subs.fetch_add(1u, std::memory_order_relaxed);
                    return g_real_tbl->sync(ctx, l);
                };

                ScopedEnvVar ev0("MAYA_Q4_GPU_EXPERTS_VRAM", "0");
                ScopedEnvVar er0("MAYA_Q4_GPU_EXPERTS_RAM", "0");
                module_backend_options msopt{};
                msopt.model_path   = gguf_path;
                msopt.backend_name = ops.info(d_lead).backend;
                msopt.gpu_ops      = &wrap_tbl;
                msopt.devices      = {ops.info(d_lead).index, ops.info(d_helper).index};
                msopt.layer_counts = {1, 1};
                msopt.repeatable   = false;
                msopt.n_ctx        = 64;
                msopt.n_seq_max    = 2;
                auto mb_ms = make_module_backend(msopt);
                const int32_t ms0 = mb_ms->seq_new();
                const int32_t t1[1] = {1};
                q4::seq_input si1{}; si1.n = 1; si1.tokens = t1;
                q4::append_options ao1{}; ao1.logits = q4::logits_mode::none;
                (void) mb_ms->append(ms0, si1, ao1);
                // Healthy controls: seq_write & rp_take/rp_write/rp_read work before quarantine!
                std::vector<uint8_t> healthy_state;
                mb_ms->seq_write(ms0, healthy_state);
                const auto rp0 = mb_ms->rp_take(ms0);
                mb_ms->rp_write(rp0.id, valid_rp_blob);
                const auto rp1 = mb_ms->rp_read(valid_rp_blob.data(), valid_rp_blob.size());
                mb_ms->rp_free(rp1.id);
                mb_ms->rp_free(rp0.id);
                if (healthy_state.empty() || valid_rp_blob.empty()) module_mixed_ok = false;

                // Now trigger stage 1's device-table upload failure (64 B = 8 * sizeof(void*) on dev 1 copy queue)
                // during prepare_disk_experts so stage 1 quarantines while stage 0 remains healthy!
                const int32_t t_more[6] = {5, 12, 17, 23, 31, 42};
                q4::seq_input si_m{}; si_m.n = 6; si_m.tokens = t_more;
                g_fail_tbl_upload.store(true, std::memory_order_relaxed);
                bool ms_append_threw = false;
                try { (void) mb_ms->append(ms0, si_m, ao1); } catch (...) { ms_append_threw = true; }
                g_fail_tbl_upload.store(false, std::memory_order_relaxed);

                auto expect_mb_refused = [&](const char * nm, const auto & fn) {
                    const uint64_t s0_b = g_mod_subs.load(std::memory_order_relaxed);
                    bool threw = false, has_q = false;
                    try {
                        fn();
                    } catch (const std::exception & ex) {
                        threw = true;
                        const std::string m = ex.what();
                        has_q = (m.find("unusable") != std::string::npos || m.find("quarant") != std::string::npos);
                    }
                    const uint64_t s1_b = g_mod_subs.load(std::memory_order_relaxed);
                    if (!threw || !has_q || s1_b != s0_b) {
                        std::printf("    [5l-2 mb P0.4 diag] %s threw=%d has_q=%d subs=%" PRIu64 "\n",
                                    nm, threw ? 1 : 0, has_q ? 1 : 0, s1_b - s0_b);
                        module_mixed_ok = false;
                    }
                };
                if (!ms_append_threw) {
                    std::printf("    [5l-2 mb P0.4 diag] append did not quarantine!\n");
                    module_mixed_ok = false;
                } else {
                    std::vector<uint8_t> q_state;
                    expect_mb_refused("seq_write", [&]() { mb_ms->seq_write(ms0, q_state); });
                    expect_mb_refused("rp_read", [&]() { (void) mb_ms->rp_read(valid_rp_blob.data(), valid_rp_blob.size()); });
                    expect_mb_refused("seq_new(select_model_slot)", [&]() { (void) mb_ms->seq_new(); });
                    expect_mb_refused("seq_clear(select_model_slot)", [&]() { mb_ms->seq_clear(ms0); });
                }
            }
        } catch (const std::exception & ex) {
            std::printf("    [5l-2 modMix diag] ex: %s\n", ex.what());
            module_mixed_ok = false;
        } catch (...) {
            module_mixed_ok = false;
        }
    }

    // 4) Fault-injection B: XOR-preserving address-swap readback mismatch on helper table MUST quarantine (NOT VetoedClean)!
    FaultInjectingDevOps fops_swap(ops);
    fops_swap.force_discrete_dev  = d_lead;
    fops_swap.swap_readback_dev   = d_helper;
    fops_swap.swap_readback_bytes = 8u * sizeof(const uint8_t *);
    auto m_swap = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_swap, d_lead, false);
    m_swap->set_hy4_expert_helper_device(d_helper);
    bool swap_threw = false;
    try {
        m_swap->preload_weights(16u);
    } catch (...) {
        swap_threw = true;
    }
    const bool swap_quar_ok = fops_swap.swap_readback_triggered && swap_threw && m_swap->is_unusable();
    m_swap.reset();

    // 5) F6.1.4: Direct multi-model helpers (run_multistage_step & run_hy4_tp_step) MUST preflight every stage/rank
    //    before mutating rank 0 or starting work, AND preserve rank 0 verify_window_mode via noexcept restore!
    bool f614_direct_preflight_ok = true;
    {
        FaultInjectingDevOps fops_ms(ops);
        fops_ms.force_discrete_dev = d_helper;
        auto s0 = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_ms, d_lead, false);
        auto s1 = std::make_unique<gpu_model>(mod, inst.get(), *src, binder, files->files.n_layer, geom, fops_ms, d_helper, false);
        s0->preload_weights(16u);
        s1->set_hy4_expert_helper_device(d_lead);
        s1->preload_weights(16u);
        // Quarantine s1 (rank 1) while s0 (rank 0) stays healthy with verify_window_mode() == false!
        s0->set_verify_window_mode(false);
        fops_ms.fail_next_sync_dev = d_lead;
        try { s1->reset_expert_pool_cold(); } catch (...) {}
        fops_ms.fail_next_sync_dev = -1;
        if (!s1->is_unusable() || s0->is_unusable() || s0->verify_window_mode()) {
            f614_direct_preflight_ok = false;
        } else {
            const uint64_t subs_before = fops_ms.submissions.load(std::memory_order_relaxed);
            bool ms_threw = false;
            try {
                uint32_t am = 0u;
                maya::e2e::run_multistage_step(fops_ms, {s0.get(), s1.get()}, {d_lead, d_helper},
                                               prompt, 4u, true, false, &am, nullptr);
            } catch (...) {
                ms_threw = true;
            }
            const uint64_t subs_after_ms = fops_ms.submissions.load(std::memory_order_relaxed);

            maya::exec::MultiGpuAllReduce comm(fops_ms, {d_lead, d_helper}, 0, false, 256u);
            const uint64_t subs_before_tp = fops_ms.submissions.load(std::memory_order_relaxed);
            bool tp_threw = false;
            try {
                uint32_t am = 0u;
                maya::e2e::run_hy4_tp_step(fops_ms, {s0.get(), s1.get()}, {d_lead, d_helper}, comm,
                                           nullptr, -1, prompt, 4u, false, true, false, &am, nullptr,
                                           nullptr, /*record_window=*/true);
            } catch (...) {
                tp_threw = true;
            }
            const uint64_t subs_after_tp = fops_ms.submissions.load(std::memory_order_relaxed);

            // Also verify F6.1.4 null-rank (ranks[0]==nullptr!) and quarantined-rank preflights on
            // run_ds4_multigroup_tp_step, run_nc_tp_step, and run_glm53_tp_step with 0 submissions!
            auto expect_tp_reject = [&](const char * tag, const auto & fn, const char * needle) {
                const uint64_t sb = fops_ms.submissions.load(std::memory_order_relaxed);
                bool ok = false;
                try {
                    fn();
                } catch (const std::exception & ex) {
                    ok = (std::string(ex.what()).find(needle) != std::string::npos);
                }
                const uint64_t sa = fops_ms.submissions.load(std::memory_order_relaxed);
                if (!ok || sa != sb) {
                    std::printf("    [5l-2 F6.1.4 %s diag] ok=%d dsub=%llu\n",
                                tag, ok ? 1 : 0, (unsigned long long) (sa - sb));
                    f614_direct_preflight_ok = false;
                }
            };
            maya::e2e::ds4_tp_stage_exec ds4_null{};
            ds4_null.ranks = {nullptr, s1.get()};
            ds4_null.devs  = {d_lead, d_helper};
            ds4_null.comm  = &comm;
            ds4_null.layer_begin = 0; ds4_null.layer_end = 2; ds4_null.holds_head = true;
            expect_tp_reject("ds4_null_r0", [&]() {
                uint32_t am = 0u;
                maya::e2e::run_ds4_multigroup_tp_step(fops_ms, {ds4_null}, prompt, 4u, false, true, false, &am, nullptr);
            }, "null rank");
            maya::e2e::ds4_tp_stage_exec ds4_quar = ds4_null;
            ds4_quar.ranks = {s0.get(), s1.get()};
            expect_tp_reject("ds4_quar_r1", [&]() {
                uint32_t am = 0u;
                maya::e2e::run_ds4_multigroup_tp_step(fops_ms, {ds4_quar}, prompt, 4u, false, true, false, &am, nullptr);
            }, "unusable");
            expect_tp_reject("nc_null_r0", [&]() {
                uint32_t am = 0u;
                maya::e2e::run_nc_tp_step(fops_ms, {nullptr, s1.get()}, {d_lead, d_helper}, comm,
                                          prompt, 4u, false, true, false, &am, nullptr);
            }, "null rank");
            expect_tp_reject("nc_quar_r1", [&]() {
                uint32_t am = 0u;
                maya::e2e::run_nc_tp_step(fops_ms, {s0.get(), s1.get()}, {d_lead, d_helper}, comm,
                                          prompt, 4u, false, true, false, &am, nullptr);
            }, "unusable");
            expect_tp_reject("glm53_null_r0", [&]() {
                uint32_t am = 0u;
                maya::e2e::run_glm53_tp_step(fops_ms, {nullptr, s1.get()}, {d_lead, d_helper}, comm,
                                             prompt, 4u, false, true, false, &am, nullptr);
            }, "null rank");
            expect_tp_reject("glm53_quar_r1", [&]() {
                uint32_t am = 0u;
                maya::e2e::run_glm53_tp_step(fops_ms, {s0.get(), s1.get()}, {d_lead, d_helper}, comm,
                                             prompt, 4u, false, true, false, &am, nullptr);
            }, "unusable");

            if (!ms_threw || (subs_after_ms != subs_before) ||
                !tp_threw || (subs_after_tp != subs_before_tp) || s0->verify_window_mode()) {
                std::printf("    [5l-2 F6.1.4 diag] ms=%d(dsub=%llu) tp=%d(dsub=%llu) vwm0=%d\n",
                            ms_threw ? 1 : 0, (unsigned long long) (subs_after_ms - subs_before),
                            tp_threw ? 1 : 0, (unsigned long long) (subs_after_tp - subs_before_tp),
                            s0->verify_window_mode() ? 1 : 0);
                f614_direct_preflight_ok = false;
            }
        }
        s1.reset();
        s0.reset();
    }

    if (!(tbl0_ok && graph_replay_ok && run0_ok && tbl1_ok && run1_ok && tbl2_ok && run2_ok &&
          sync_quar_ok && grow_lead_wait_ok && lead_and_peer_fail_ok && deferred_alloc_reclaim_ok &&
          f511_concurrent_cap_ok && module_mixed_ok && swap_quar_ok && f614_direct_preflight_ok)) {
        std::printf("    [5l-2 diag] tbl0=%d(c=%u) greplay=%d run0=%d tbl1=%d(sp=%d,c=%u) run1=%d tbl2=%d(c=%u,df=%d) run2=%d syncQ=%d growLW=%d lpF=%d defRec=%d f511=%d modMix=%d swapQ=%d f614=%d\n",
                    tbl0_ok ? 1 : 0, cold0, graph_replay_ok ? 1 : 0, run0_ok ? 1 : 0,
                    tbl1_ok ? 1 : 0, dec_sp.spilled_experts ? 1 : 0, cold1, run1_ok ? 1 : 0,
                    tbl2_ok ? 1 : 0, cold2, df_snap_ok ? 1 : 0, run2_ok ? 1 : 0, sync_quar_ok ? 1 : 0,
                    grow_lead_wait_ok ? 1 : 0, lead_and_peer_fail_ok ? 1 : 0,
                    deferred_alloc_reclaim_ok ? 1 : 0, f511_concurrent_cap_ok ? 1 : 0,
                    module_mixed_ok ? 1 : 0, swap_quar_ok ? 1 : 0, f614_direct_preflight_ok ? 1 : 0);
    }

    check(tbl0_ok && graph_replay_ok && run0_ok && tbl1_ok && run1_ok && tbl2_ok && run2_ok &&
              sync_quar_ok && grow_lead_wait_ok && lead_and_peer_fail_ok && deferred_alloc_reclaim_ok &&
              f511_concurrent_cap_ok && module_mixed_ok && swap_quar_ok && f614_direct_preflight_ok,
          "P0.4/F0.1/P1.9/F5.1.1/F6.1.4 Production 2-device gpu_model: exact address reconcile, active DFly2 snap reset, strict deferred reclaim, concurrent Client capture & direct multi-model preflight");
}

// -----------------------------------------------------------------------------
// Real 2-device Hy4 spill + reset_cold single-expert numerical oracle (P0.4 + F0.1):
// Compares summed (lead VRAM-only + helper cold) output for EVERY expert e=0..NE-1
// before pressure, after spill, and after reset_cold against an independent CPU
// single-owner reference, proving exact 1x contribution (NEVER 2x or 0x!) AND
// verifying device pointer-table XOR across ALL 3 routed tensors (gate/up/down).
// -----------------------------------------------------------------------------
void run_two_device_hy4_oracle(q4_dev_ops & ops, int d_lead, int d_helper) {
    using namespace maya::exec;
    std::printf("\n=== 2-Device Hy4 Spill + reset_cold Single-Expert Numerical Oracle (lead=%d, helper=%d) ===\n",
                d_lead, d_helper);
    const uint32_t NE = 8, NIN = 256, NOUT = 128;
    const size_t rb_in  = q4::row_bytes(q4::T_Q8_0, NIN);
    const size_t rb_out = q4::row_bytes(q4::T_Q8_0, NOUT);
    const size_t g_bytes = (size_t) NE * NOUT * rb_in;
    const size_t u_bytes = (size_t) NE * NOUT * rb_in;
    const size_t d_bytes = (size_t) NE * NIN * rb_out;

    Rng rng(0xf010aabbull + (uint64_t) d_lead * 31u + (uint64_t) d_helper);
    std::vector<uint8_t> wg(g_bytes, 0u), wu(u_bytes, 0u), wd(d_bytes, 0u);
    std::vector<float>   fg((size_t) NE * NOUT * NIN), fu((size_t) NE * NOUT * NIN), fd((size_t) NE * NIN * NOUT);
    for (uint32_t e = 0; e < NE; ++e) {
        const float esc = 0.25f + 0.1f * (float) e;
        for (uint32_t r = 0; r < NOUT; ++r) {
            for (uint32_t c = 0; c < NIN; ++c) {
                fg[((size_t) e * NOUT + r) * NIN + c] = esc * rng.uniform(-0.4f, 0.4f);
                fu[((size_t) e * NOUT + r) * NIN + c] = esc * rng.uniform(-0.4f, 0.4f);
            }
            quantize_q8_0_row(&fg[((size_t) e * NOUT + r) * NIN], (int) NIN,
                              wg.data() + ((size_t) e * NOUT + r) * rb_in);
            quantize_q8_0_row(&fu[((size_t) e * NOUT + r) * NIN], (int) NIN,
                              wu.data() + ((size_t) e * NOUT + r) * rb_in);
        }
        for (uint32_t r = 0; r < NIN; ++r) {
            for (uint32_t c = 0; c < NOUT; ++c) {
                fd[((size_t) e * NIN + r) * NOUT + c] = esc * rng.uniform(-0.4f, 0.4f);
            }
            quantize_q8_0_row(&fd[((size_t) e * NIN + r) * NOUT], (int) NOUT,
                              wd.data() + ((size_t) e * NIN + r) * rb_out);
        }
    }

    auto make_t = [&](const char * name, uint32_t n0, uint32_t n1, const std::vector<uint8_t> & b) {
        q4::gguf_tensor t{};
        t.name = name; t.n_dims = 3; t.ne[0] = n0; t.ne[1] = n1; t.ne[2] = NE; t.ne[3] = 1;
        t.type = q4::T_Q8_0; t.data = b.data(); t.nbytes = b.size();
        return t;
    };
    const q4::gguf_tensor tg = make_t("blk.0.ffn_gate_exps.weight", NIN, NOUT, wg);
    const q4::gguf_tensor tu = make_t("blk.0.ffn_up_exps.weight", NIN, NOUT, wu);
    const q4::gguf_tensor td = make_t("blk.0.ffn_down_exps.weight", NOUT, NIN, wd);

    q4_launch l_lead{}; l_lead.dev = d_lead; l_lead.queue = q4_queue_compute; l_lead.mode.fast = 1;
    q4_launch l_hlp{};  l_hlp.dev  = d_helper; l_hlp.queue = q4_queue_compute; l_hlp.mode.fast = 1;

    // Input x[NIN] and independent single-owner CPU reference for every expert e=0..NE-1.
    std::vector<float> hx(NIN);
    for (uint32_t c = 0; c < NIN; ++c) hx[c] = rng.uniform(-0.8f, 0.8f);
    std::vector<std::vector<float>> ref_y(NE, std::vector<float>(NIN, 0.0f));
    auto deq_q8_dot = [](const uint8_t * row, const float * x, uint32_t n) -> float {
        double s = 0.0;
        for (uint32_t b = 0; b < n / 32u; ++b) {
            const uint8_t * blk = row + (size_t) b * 34u;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            for (uint32_t i = 0; i < 32u; ++i) {
                s += (double) (d * (float) (int8_t) blk[2 + i]) * (double) x[b * 32u + i];
            }
        }
        return (float) s;
    };
    for (uint32_t e = 0; e < NE; ++e) {
        std::vector<float> act(NOUT);
        for (uint32_t r = 0; r < NOUT; ++r) {
            const float gv = deq_q8_dot(wg.data() + ((size_t) e * NOUT + r) * rb_in, hx.data(), NIN);
            const float uv = deq_q8_dot(wu.data() + ((size_t) e * NOUT + r) * rb_in, hx.data(), NIN);
            act[r] = (gv / (1.0f + std::exp(-gv))) * uv;
        }
        for (uint32_t r = 0; r < NIN; ++r) {
            ref_y[e][r] = deq_q8_dot(wd.data() + ((size_t) e * NIN + r) * rb_out, act.data(), NOUT);
        }
    }

    // Helper storage on d_helper mirroring gpu_model::Hy4ExpertHelper (cold-only pointer tables).
    struct HelperMirror {
        bool active = false;
        void * d_blob[3] = {};
        void * d_ptrs[3] = {};
        std::vector<const uint8_t *> h_ptrs[3];
        void clear(q4_dev_ops & ops_r, int dev) {
            for (int ti = 0; ti < 3; ++ti) {
                if (d_ptrs[ti]) { ops_r.release(dev, d_ptrs[ti], q4_mem::device); d_ptrs[ti] = nullptr; }
                if (d_blob[ti]) { ops_r.release(dev, d_blob[ti], q4_mem::device); d_blob[ti] = nullptr; }
                h_ptrs[ti].clear();
            }
            active = false;
        }
    } hlp;

    auto rebuild_helper = [&](const ExpertPool & pool, uint32_t g0) {
        hlp.clear(ops, d_helper);
        std::vector<uint32_t> cold;
        for (uint32_t e = 0; e < NE; ++e) {
            if (!pool.is_vram_resident(g0, e)) cold.push_back(e);
        }
        if (cold.empty()) return;
        const size_t slice_b[3] = {(size_t) NOUT * rb_in, (size_t) NOUT * rb_in, (size_t) NIN * rb_out};
        const std::vector<uint8_t> * src_v[3] = {&wg, &wu, &wd};
        for (int ti = 0; ti < 3; ++ti) {
            hlp.d_blob[ti] = ops.alloc(d_helper, cold.size() * slice_b[ti], q4_mem::device);
            hlp.h_ptrs[ti].assign(NE, nullptr);
            uint8_t * base = static_cast<uint8_t *>(hlp.d_blob[ti]);
            for (size_t ci = 0; ci < cold.size(); ++ci) {
                const uint32_t e = cold[ci];
                uint8_t * dst = base + ci * slice_b[ti];
                ops.copy(l_hlp, dst, src_v[ti]->data() + (size_t) e * slice_b[ti], slice_b[ti]);
                hlp.h_ptrs[ti][e] = dst;
            }
            hlp.d_ptrs[ti] = ops.alloc(d_helper, (size_t) NE * sizeof(const uint8_t *), q4_mem::device);
            ops.copy(l_hlp, hlp.d_ptrs[ti], hlp.h_ptrs[ti].data(), (size_t) NE * sizeof(const uint8_t *));
        }
        ops.sync(l_hlp);
        hlp.active = true;
    };

    // Device scratch on lead & helper for single-expert execution.
    void * dx_l  = ops.alloc(d_lead, NIN * sizeof(float), q4_mem::device);
    void * dsel_l = ops.alloc(d_lead, sizeof(int32_t), q4_mem::device);
    void * dwt_l = ops.alloc(d_lead, sizeof(float), q4_mem::device);
    void * dact_l = ops.alloc(d_lead, NOUT * sizeof(float), q4_mem::device);
    void * dlan_l = ops.alloc(d_lead, NIN * sizeof(float), q4_mem::device);
    void * dsh_l  = ops.alloc(d_lead, NIN * sizeof(float), q4_mem::device);
    void * dout_l = ops.alloc(d_lead, NIN * sizeof(float), q4_mem::device);
    void * dx_h  = ops.alloc(d_helper, NIN * sizeof(float), q4_mem::device);
    void * dsel_h = ops.alloc(d_helper, sizeof(int32_t), q4_mem::device);
    void * dwt_h = ops.alloc(d_helper, sizeof(float), q4_mem::device);
    void * dact_h = ops.alloc(d_helper, NOUT * sizeof(float), q4_mem::device);
    void * dlan_h = ops.alloc(d_helper, NIN * sizeof(float), q4_mem::device);
    void * dsh_h  = ops.alloc(d_helper, NIN * sizeof(float), q4_mem::device);
    void * dout_h = ops.alloc(d_helper, NIN * sizeof(float), q4_mem::device);
    const float one_w = 1.0f;
    ops.copy(l_lead, dx_l, hx.data(), NIN * sizeof(float));
    ops.copy(l_lead, dwt_l, &one_w, sizeof(float));
    ops.fill(l_lead, dsh_l, 0, NIN * sizeof(float));
    ops.copy(l_hlp, dx_h, hx.data(), NIN * sizeof(float));
    ops.copy(l_hlp, dwt_h, &one_w, sizeof(float));
    ops.fill(l_hlp, dsh_h, 0, NIN * sizeof(float));

    auto eval_single_expert = [&](const ExpertPool & pool, uint32_t g0, uint32_t e,
                                  std::vector<float> & sum_out, bool & xor_ok) {
        // Verify device pointer-table XOR across ALL 3 tensors!
        xor_ok = true;
        std::vector<const uint8_t *> lead_p[3], hlp_p[3];
        for (uint32_t ti = 0; ti < 3; ++ti) {
            const q4_wdesc wv = pool.wdesc_vram_only(g0, ti);
            lead_p[ti].assign(NE, nullptr);
            if (wv.experts != nullptr) {
                ops.copy(l_lead, lead_p[ti].data(), wv.experts, (size_t) NE * sizeof(const uint8_t *));
            } else if (wv.data != nullptr) {
                lead_p[ti].assign(NE, wv.data);
            }
            hlp_p[ti].assign(NE, nullptr);
            if (hlp.active && hlp.d_ptrs[ti] != nullptr) {
                ops.copy(l_hlp, hlp_p[ti].data(), hlp.d_ptrs[ti], (size_t) NE * sizeof(const uint8_t *));
            }
        }
        ops.sync(l_lead);
        ops.sync(l_hlp);
        for (uint32_t ti = 0; ti < 3; ++ti) {
            const bool on_l = (lead_p[ti][e] != nullptr);
            const bool on_h = (hlp_p[ti][e] != nullptr);
            if (on_l == on_h) xor_ok = false;  // MUST be strictly XOR (1 owner, never 2x or 0x)!
        }

        const int32_t e32 = (int32_t) e;
        ops.copy(l_lead, dsel_l, &e32, sizeof(int32_t));
        ops.fill(l_lead, dact_l, 0, NOUT * sizeof(float));
        ops.fill(l_lead, dout_l, 0, NIN * sizeof(float));
        // Run lead VRAM-only tables
        {
            q4a_hy4 gu{};
            gu.op = q4_hy4_moe_gu_clamp; gu.T = 1; gu.n_expert = (int32_t) NE; gu.top_k = 1; gu.mode = 0;
            gu.x = static_cast<const float *>(dx_l); gu.sel_idx = static_cast<int32_t *>(dsel_l);
            gu.out = static_cast<float *>(dact_l);
            gu.w_g = pool.wdesc_vram_only(g0, 0);
            gu.w_u = pool.wdesc_vram_only(g0, 1);
            ops.hy4_ext(l_lead, gu);

            q4a_moe md{};
            md.gate = pool.wdesc_vram_only(g0, 0);
            md.up   = pool.wdesc_vram_only(g0, 1);
            md.down = pool.wdesc_vram_only(g0, 2);
            md.cur  = static_cast<const float *>(dx_l); md.ldx = (int32_t) NIN;
            md.T = 1; md.k0 = 1; md.k_il = 1; md.n_expert = (int32_t) NE; md.n_ff = (int32_t) NOUT; md.n_embd = (int32_t) NIN;
            md.sel = static_cast<const int32_t *>(dsel_l); md.lsel = 1;
            md.wts = static_cast<const float *>(dwt_l); md.lwt = 1;
            md.act = static_cast<float *>(dact_l); md.lda = (int32_t) NOUT;
            md.lane = static_cast<float *>(dlan_l); md.ldlane = (int32_t) NIN;
            md.sh = static_cast<const float *>(dsh_l); md.ldh = (int32_t) NIN;
            md.out = static_cast<float *>(dout_l); md.ldo = (int32_t) NIN;
            ops.fill(l_lead, dlan_l, 0, NIN * sizeof(float));
            ops.moe_down(l_lead, md);
        }
        ops.sync(l_lead);
        std::vector<float> y_l(NIN, 0.0f), y_h(NIN, 0.0f);
        ops.copy(l_lead, y_l.data(), dout_l, NIN * sizeof(float));
        ops.sync(l_lead);

        if (hlp.active) {
            ops.copy(l_hlp, dsel_h, &e32, sizeof(int32_t));
            ops.fill(l_hlp, dact_h, 0, NOUT * sizeof(float));
            ops.fill(l_hlp, dout_h, 0, NIN * sizeof(float));
            q4_wdesc hg{}, hu{}, hd{};
            hg.experts = static_cast<const uint8_t * const *>(hlp.d_ptrs[0]);
            hg.type = q4::T_Q8_0; hg.n_in = (int32_t) NIN; hg.n_out = (int32_t) NOUT; hg.row_bytes = rb_in;
            hu = hg; hu.experts = static_cast<const uint8_t * const *>(hlp.d_ptrs[1]);
            hd.experts = static_cast<const uint8_t * const *>(hlp.d_ptrs[2]);
            hd.type = q4::T_Q8_0; hd.n_in = (int32_t) NOUT; hd.n_out = (int32_t) NIN; hd.row_bytes = rb_out;

            q4a_hy4 gu{};
            gu.op = q4_hy4_moe_gu_clamp; gu.T = 1; gu.n_expert = (int32_t) NE; gu.top_k = 1; gu.mode = 0;
            gu.x = static_cast<const float *>(dx_h); gu.sel_idx = static_cast<int32_t *>(dsel_h);
            gu.out = static_cast<float *>(dact_h); gu.w_g = hg; gu.w_u = hu;
            ops.hy4_ext(l_hlp, gu);

            q4a_moe md{};
            md.gate = hg;
            md.up   = hu;
            md.down = hd;
            md.cur  = static_cast<const float *>(dx_h); md.ldx = (int32_t) NIN;
            md.T = 1; md.k0 = 1; md.k_il = 1; md.n_expert = (int32_t) NE; md.n_ff = (int32_t) NOUT; md.n_embd = (int32_t) NIN;
            md.sel = static_cast<const int32_t *>(dsel_h); md.lsel = 1;
            md.wts = static_cast<const float *>(dwt_h); md.lwt = 1;
            md.act = static_cast<float *>(dact_h); md.lda = (int32_t) NOUT;
            md.lane = static_cast<float *>(dlan_h); md.ldlane = (int32_t) NIN;
            md.sh = static_cast<const float *>(dsh_h); md.ldh = (int32_t) NIN;
            md.out = static_cast<float *>(dout_h); md.ldo = (int32_t) NIN;
            ops.fill(l_hlp, dlan_h, 0, NIN * sizeof(float));
            ops.moe_down(l_hlp, md);
            ops.sync(l_hlp);
            ops.copy(l_hlp, y_h.data(), dout_h, NIN * sizeof(float));
            ops.sync(l_hlp);
        }
        sum_out.resize(NIN);
        for (uint32_t i = 0; i < NIN; ++i) sum_out[i] = y_l[i] + y_h[i];
    };

    ExpertPool pool;
    const uint32_t g0 = pool.register_group(0, NE, {&tg, &tu, &td});
    const uint64_t per_exp_b = (uint64_t) NOUT * rb_in * 2ull + (uint64_t) NIN * rb_out;
    // Phase 1: 6 of 8 experts fit in lead VRAM, 2 cold on helper -> mixed single group!
    pool.finalize(ops, d_lead, l_lead, /*reserve_bytes=*/0, {}, per_exp_b * 6ull,
                  /*ram_budget_override=*/0, {}, {}, nullptr, /*disable_ram_tier=*/false);
    rebuild_helper(pool, g0);

    bool phase1_ok = hlp.active;
    std::vector<uint8_t> hot_phase1(NE, 0u);
    for (uint32_t e = 0; e < NE; ++e) {
        hot_phase1[e] = pool.is_vram_resident(g0, e) ? 1u : 0u;
        std::vector<float> got;
        bool xor_ok = false;
        eval_single_expert(pool, g0, e, got, xor_ok);
        const Metrics m = compare(got, ref_y[e], (size_t) NIN);
        if (!xor_ok || m.non_fin != 0 || m.max_abs > 1e-2 || m.cos < 0.9999) phase1_ok = false;
    }

    // Phase 2: demote 3 cold VRAM experts to RAM/helper -> rebuild helper -> verify 1x output & 3-tensor XOR!
    const uint64_t demoted = pool.demote_cold_vram_experts(ops, l_lead, per_exp_b * 3ull);
    rebuild_helper(pool, g0);
    bool phase2_ok = (demoted > 0u && hlp.active);
    uint32_t spilled_e = UINT32_MAX;
    for (uint32_t e = 0; e < NE; ++e) {
        if (hot_phase1[e] != 0u && !pool.is_vram_resident(g0, e) && spilled_e == UINT32_MAX) spilled_e = e;
        std::vector<float> got;
        bool xor_ok = false;
        eval_single_expert(pool, g0, e, got, xor_ok);
        const Metrics m = compare(got, ref_y[e], (size_t) NIN);
        if (!xor_ok || m.non_fin != 0 || m.max_abs > 1e-2 || m.cos < 0.9999) phase2_ok = false;
    }

    // Phase 3: reset_cold moves spilled experts back to lead VRAM.
    // First prove oracle discrimination: BEFORE helper rebuild, spilled_e would be 2x (XOR violated & double output)!
    (void) pool.reset_cold(ops, l_lead);
    bool oracle_discriminates_2x = (spilled_e < NE);
    if (spilled_e < NE) {
        std::vector<float> got_stale;
        bool xor_stale = true;
        eval_single_expert(pool, g0, spilled_e, got_stale, xor_stale);
        std::vector<float> expected_2x(NIN);
        for (uint32_t i = 0; i < NIN; ++i) expected_2x[i] = 2.0f * ref_y[spilled_e][i];
        const Metrics m2x = compare(got_stale, expected_2x, (size_t) NIN);
        if (xor_stale || m2x.non_fin != 0 || m2x.max_abs > 2e-2 || m2x.cos < 0.9999) {
            oracle_discriminates_2x = false;
        }
    }
    // Now complete the F0.1 coherent helper rebuild transaction and verify 1x parity + XOR for ALL experts!
    rebuild_helper(pool, g0);
    bool phase3_ok = hlp.active;
    for (uint32_t e = 0; e < NE; ++e) {
        std::vector<float> got;
        bool xor_ok = false;
        eval_single_expert(pool, g0, e, got, xor_ok);
        const Metrics m = compare(got, ref_y[e], (size_t) NIN);
        if (!xor_ok || m.non_fin != 0 || m.max_abs > 1e-2 || m.cos < 0.9999) phase3_ok = false;
    }

    check(phase1_ok && phase2_ok && oracle_discriminates_2x && phase3_ok,
          "P0.4/F0.1 2-device Hy4 spill + reset_cold single-expert oracle: 1x parity (pre/spill/reset), 2x discrimination & 3-tensor XOR");

    hlp.clear(ops, d_helper);
    pool.release();
    ops.release(d_lead, dx_l, q4_mem::device); ops.release(d_lead, dsel_l, q4_mem::device);
    ops.release(d_lead, dwt_l, q4_mem::device); ops.release(d_lead, dact_l, q4_mem::device);
    ops.release(d_lead, dlan_l, q4_mem::device); ops.release(d_lead, dsh_l, q4_mem::device);
    ops.release(d_lead, dout_l, q4_mem::device);
    ops.release(d_helper, dx_h, q4_mem::device); ops.release(d_helper, dsel_h, q4_mem::device);
    ops.release(d_helper, dwt_h, q4_mem::device); ops.release(d_helper, dact_h, q4_mem::device);
    ops.release(d_helper, dlan_h, q4_mem::device); ops.release(d_helper, dsh_h, q4_mem::device);
    ops.release(d_helper, dout_h, q4_mem::device);
}

}  // namespace

int main() {
    run_host_portable_suite();

    const maya_backend_ops_v1 * tbl = maya_gpu_ops_v1();
    if (!tbl) {
        std::printf("SKIP: no GPU backend compiled\n");
        return g_fail == 0 ? 77 : 1;
    }
    const auto devs = q4::probe_backend(tbl);
    if (devs.empty()) {
        std::printf("SKIP: 0 GPU devices\n");
        return g_fail == 0 ? 77 : 1;
    }
    q4::gpu_backend_options opts{};
    for (const auto & d : devs) opts.devices.push_back(d.index);
    std::unique_ptr<q4_dev_ops> ops;
    try {
        ops = q4::open_backend(tbl, opts);
    } catch (const std::exception & ex) {
        // N1.4: unexpected open_backend failure when devices were probed MUST fail (not skip 77!).
        std::printf("  FAIL  open_backend failed unexpectedly with %zu probed device(s): %s\n",
                    devs.size(), ex.what());
        return 1;
    }
    const int nd = ops->n_devices();
    if (nd <= 0) {
        std::printf("  FAIL  probe_backend found %zu device(s) but open_backend reported %d devices\n",
                    devs.size(), nd);
        return 1;
    }
    for (int d = 0; d < nd; ++d) {
        run_device_suite(*ops, d);
        run_g01_mixed_vram_ram_disk_test(*ops, d);
        run_production_gpu_model_quarantine_test(*ops, d);
    }
    if (nd >= 2) {
        run_two_device_hy4_oracle(*ops, 0, 1);
        run_two_device_hy4_oracle(*ops, 1, 0);
        run_production_two_device_hy4_test(*ops, 0, 1);
        run_production_two_device_hy4_test(*ops, 1, 0);
    }
    std::printf("\nH41i + RDNA/HIP R3 test summary: %d passed, %d skipped, %d failed across %d device(s)\n",
                g_pass, g_skip, g_fail, nd);
    return g_fail == 0 ? 0 : 1;
}
