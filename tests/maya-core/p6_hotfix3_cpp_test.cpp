// Spec: docs/maya-core/spec/test-runner.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// Focused C++ unit tests for Phase 6 Hotfix 3:
//   1a. DS4 multi-stage / TP=2 agree_ds4_multistage_kv_format engaging MLA_FP4 + idx_i8 from
//       token 0 whenever planned_max_context >= 65536 on <= 24 GiB GPUs (and negative controls).
//   1b. TpWorkerPool watchdog resolving MAYA_Q4_WATCHDOG_S when MAYA_TP_WORKER_WATCHDOG_MS is
//       unset, while preserving explicit MAYA_TP_WORKER_WATCHDOG_MS precedence and overflow safety.
//   2.  T_Q4_0 CPU RAM expert lane kernel availability (has_kernels(wt::Q4_0) == true),
//       bit-exact SIMD vs scalar parity (q4_cpu + hybrid_gemm_q4_0), determinism, and speedup
//       microbenchmark vs scalar dequantize_row + dot8.
//   3a. Heterogeneous nested-bracket lead-helper[head=...](lead=gpu<d>:<N>L[...], helper=...)
//       summary parsing and plan reconciliation (plus fail-closed malformed/mismatched rejection).
//   3b. Hy4.1 T=1 vs T=9..16 verify-window exact parity with Expert 0 VRAM-resident and masked
//       CPU RAM slots (q4k_moevf_body + full synthetic Hy4.1 T_Q4_0 gpu_model on CPU-EMU).
//   4.  DS4 EXL3 dynamic promotion non-frozen in non-repeatable mode (0 in repeatable mode),
//       concurrent TSan-clean Exl3NumaColdStore eager pre-population without MADV_DONTNEED
//       corruption, and 4x chunk-4096 VRAM headroom budget tightening.

#include "cpu/q4_cpu.h"
#include "cpu/q4_cpu_exl3.h"
#include "cpu/q4_cpu_hybrid_sprint.h"
#include "gpu/q4a_ds4.h"
#include "gpu/q4a_moe.h"
#include "gpu/q4g_exl3_fast.h"
#include "gpu/q4g_tp_allreduce.h"
#include "q4_backend.h"
#include "q4_dev.h"
#include "q4_dev_forward.h"
#include "q4_exl3_load.h"
#include "q4_gguf.h"
#include "q4_quant.h"
#include "q4_threads.h"
#include "src/exec/cpu_ram_lane.h"
#include "src/exec/expert_pool.h"
#include "src/exec/gpu_model.h"
#include "src/exec/inspect.h"
#include "src/exec/multi_gpu_tp.h"
#include "src/exec/runtime_policy.h"
#include "src/exec/tp_worker_pool.h"
#include "src/loader/gguf_model.h"
#include "src/loader/modules.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace maya::loader {
Registry builtin_registry(const Paths &);
}

namespace {

int g_pass = 0;
int g_fail = 0;

void require(bool ok, const std::string &msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        std::fflush(stderr);
        ++g_fail;
    } else {
        std::printf("PASS: %s\n", msg.c_str());
        std::fflush(stdout);
        ++g_pass;
    }
}

void set_env_var(const char *name, const char *val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) {
        setenv(name, val, 1);
    } else {
        unsetenv(name);
    }
#endif
}

struct ScopedEnv {
    std::string name;
    bool        had_prev = false;
    std::string prev;

    ScopedEnv(const char *n, const char *val) : name(n) {
        if (const char *old = std::getenv(n)) {
            had_prev = true;
            prev     = old;
        }
        set_env_var(n, val);
    }
    ~ScopedEnv() {
        if (had_prev) {
            set_env_var(name.c_str(), prev.c_str());
        } else {
            set_env_var(name.c_str(), nullptr);
        }
    }
};

uint64_t fnv1a(const std::string &s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

double unit_of(uint64_t seed, size_t i) {
    uint64_t x = seed ^ (static_cast<uint64_t>(i) * 0x9e3779b97f4a7c15ull + 0xb7e151628aed2a6bull);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<double>(x >> 11) / static_cast<double>(1ull << 53) * 2.0 - 1.0;
}

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

float max_abs_diff(const float *a, const float *b, size_t n) {
    float mx = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        const float d = std::fabs(a[i] - b[i]);
        if (std::isnan(d)) return std::numeric_limits<float>::infinity();
        if (d > mx) mx = d;
    }
    return mx;
}

double min_row_cosine(const float *a, const float *b, size_t n_rows, size_t dim) {
    double mn = 1.0;
    for (size_t r = 0u; r < n_rows; ++r) {
        const double c = cosine_sim(a + r * dim, b + r * dim, dim);
        if (c < mn) mn = c;
    }
    return mn;
}

// Reference scalar dot8 matching q4_cpu's old scalar fallback path.
float scalar_dot8(const float *a, const float *b, int64_t n) {
    if (n <= 0) return 0.0f;
    const size_t un = static_cast<size_t>(n);
    const size_t n8 = un & ~size_t{7u};
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (size_t i = 0u; i < n8; i += 8u) {
        for (size_t k = 0u; k < 8u; ++k) {
            acc[k] += a[i + k] * b[i + k];
        }
    }
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (size_t k = 0u; k < (un & 7u); ++k) s += a[n8 + k] * b[n8 + k];
    return s;
}

// -----------------------------------------------------------------------------
// Test 1B: TpWorkerPool watchdog resolution honoring MAYA_Q4_WATCHDOG_S
// -----------------------------------------------------------------------------
void test_tp_worker_watchdog_resolution() {
    using namespace maya::exec;

    // Default fallback when both env vars are unset.
    require(tp_pool_resolve_watchdog_ms(nullptr, nullptr, 30000u) == 30000u,
            "1B: default watchdog is 30000 ms when both env vars unset");

    // Honor MAYA_Q4_WATCHDOG_S when MAYA_TP_WORKER_WATCHDOG_MS is unset.
    require(tp_pool_resolve_watchdog_ms(nullptr, "7200", 30000u) == 7200000u,
            "1B: MAYA_Q4_WATCHDOG_S=7200 resolves to 7200000 ms");
    require(tp_pool_resolve_watchdog_ms(nullptr, "1800", 30000u) == 1800000u,
            "1B: MAYA_Q4_WATCHDOG_S=1800 resolves to 1800000 ms");
    require(tp_pool_resolve_watchdog_ms(nullptr, "0", 30000u) == 0u,
            "1B: MAYA_Q4_WATCHDOG_S=0 disables watchdog");
    require(tp_pool_resolve_watchdog_ms(nullptr, "5", 30000u) == 30000u,
            "1B: small MAYA_Q4_WATCHDOG_S=5 floors cleanly at default 30000 ms");

    // Overflow and malformed guards.
    constexpr uint64_t kMaxMs = 7ull * 86400ull * 1000ull;
    require(tp_pool_resolve_watchdog_ms(nullptr, "18446744073709551615", 30000u) == kMaxMs,
            "1B: huge MAYA_Q4_WATCHDOG_S clamps safely without *1000 overflow");
    require(tp_pool_resolve_watchdog_ms(nullptr, "99999999999999999999999999999", 30000u) == 30000u,
            "1B: overflowing decimal string falls back to default");
    require(tp_pool_resolve_watchdog_ms(nullptr, "-100", 30000u) == 30000u &&
                tp_pool_resolve_watchdog_ms(nullptr, "7200s", 30000u) == 30000u &&
                tp_pool_resolve_watchdog_ms(nullptr, " 7200", 30000u) == 30000u,
            "1B: signed/trailing-garbage/whitespace MAYA_Q4_WATCHDOG_S rejected safely");

    // Explicit MAYA_TP_WORKER_WATCHDOG_MS precedence (including 0).
    require(tp_pool_resolve_watchdog_ms("45000", "7200", 30000u) == 45000u,
            "1B: explicit MAYA_TP_WORKER_WATCHDOG_MS overrides MAYA_Q4_WATCHDOG_S");
    require(tp_pool_resolve_watchdog_ms("0", "7200", 30000u) == 0u,
            "1B: explicit MAYA_TP_WORKER_WATCHDOG_MS=0 overrides MAYA_Q4_WATCHDOG_S");
    require(tp_pool_resolve_watchdog_ms("bogus", "7200", 30000u) == 7200000u,
            "1B: malformed MAYA_TP_WORKER_WATCHDOG_MS falls through to valid MAYA_Q4_WATCHDOG_S");

    // Unified 7-day cap (604,800,000 ms), cap+1, 10^13, max uint64, and decimal overflow parity.
    constexpr uint64_t kCapMs = 604800000ull;
    struct WatchdogMatrixCase {
        const char *ms_env;
        const char *s_env;
        uint64_t    expect_ms;
    };
    const WatchdogMatrixCase matrix[] = {
        {nullptr, "604800", kCapMs},
        {nullptr, "604801", kCapMs},
        {"604800000", "0", kCapMs},
        {"604800001", "0", kCapMs},
        {"10000000000000", nullptr, kCapMs},
        {"18446744073709551615", nullptr, kCapMs},
        {nullptr, "18446744073709551615", kCapMs},
        {"99999999999999999999999999999", nullptr, 30000ull},
        {"99999999999999999999999999999", "7200", 7200000ull},
        {nullptr, "99999999999999999999999999999", 30000ull},
    };
    bool matrix_ok = true;
    for (const auto &tc : matrix) {
        const uint64_t host_v = tp_pool_resolve_watchdog_ms(tc.ms_env, tc.s_env, 30000u);
        if (host_v != tc.expect_ms) matrix_ok = false;
    }
    require(matrix_ok,
            "1B: unified watchdog resolver matches exact bounds at cap, cap+1, 10^13, max uint64, and decimal overflow");
    require(tp_pool_parse_watchdog_ms("604800001", 30000u) == kCapMs &&
                tp_pool_parse_watchdog_ms("18446744073709551615", 30000u) == kCapMs,
            "1B: tp_pool_parse_watchdog_ms bounds explicit ms at 604800000 ms");

    // Checked saturating steady_clock deadline arithmetic immune to signed 64-bit nanosecond overflow.
    {
        const auto now     = std::chrono::steady_clock::now();
        const auto dl_1e13 = tp_pool_safe_deadline(now, 10000000000000ull);
        const auto dl_max  = tp_pool_safe_deadline(now, UINT64_MAX);
        const auto dl_sat  = tp_pool_safe_deadline(std::chrono::steady_clock::time_point::max(), 1000ull);
        require(dl_1e13 > now && dl_max > now && dl_sat == std::chrono::steady_clock::time_point::max(),
                "1B: tp_pool_safe_deadline saturates cleanly without signed 64-bit nanosecond overflow");

        // Live TpWorkerPool with huge programmatic watchdog and grace must not wrap deadline into the past!
        TpWorkerPool pool;
        pool.set_watchdog_ms(10000000000000ull);
        pool.set_escalation_policy(TpWorkerPool::EscalationPolicy::LogAndWait, UINT64_MAX);
        std::atomic<int> hits{0};
        pool.run(1u, [&](size_t) { hits.fetch_add(1, std::memory_order_relaxed); });
        pool.run(3u, [&](size_t) { hits.fetch_add(1, std::memory_order_relaxed); });
        require(hits.load() == 4 && !pool.is_poisoned(),
                "1B: live TpWorkerPool handles 10^13 ms watchdog and max grace without deadline wrap");
    }

    // Live TpWorkerPool constructor check under ScopedEnv (TSan exercised).
    {
        ScopedEnv e_ms("MAYA_TP_WORKER_WATCHDOG_MS", nullptr);
        ScopedEnv e_s("MAYA_Q4_WATCHDOG_S", "7200");
        TpWorkerPool pool;
        require(pool.watchdog_ms() == 7200000u,
                "1B: live TpWorkerPool honors MAYA_Q4_WATCHDOG_S=7200");
        std::atomic<int> hits{0};
        pool.run(4u, [&](size_t) { hits.fetch_add(1, std::memory_order_relaxed); });
        require(hits.load() == 4, "1B: live TpWorkerPool executes multi-rank work cleanly");
    }
    {
        ScopedEnv e_ms("MAYA_TP_WORKER_WATCHDOG_MS", "12345");
        ScopedEnv e_s("MAYA_Q4_WATCHDOG_S", "7200");
        TpWorkerPool pool;
        require(pool.watchdog_ms() == 12345u,
                "1B: live TpWorkerPool preserves explicit MAYA_TP_WORKER_WATCHDOG_MS precedence");
    }
}

// -----------------------------------------------------------------------------
// Test 2: T_Q4_0 CPU RAM expert lane availability, SIMD/scalar parity, microbench
// -----------------------------------------------------------------------------
void test_q4_0_cpu_lane_and_sprint() {
    namespace cpu = q4::cpu;
    namespace wt  = q4::cpu::wt;

    require(cpu::has_kernels(wt::Q4_0) && cpu::has_kernels(q4::T_Q4_0),
            "2: cpu::has_kernels(wt::Q4_0) == true");
    require(cpu::act_format_of(q4::T_Q4_0) == cpu::act_format::q8_32,
            "2: cpu::act_format_of(T_Q4_0) == q8_32");

    const cpu::lane *gen    = cpu::lane_for(cpu::isa::generic);
    const cpu::lane *avx2   = cpu::lane_for(cpu::isa::avx2);
    const cpu::lane *avx512 = cpu::lane_for(cpu::isa::avx512);
    require(gen != nullptr, "2: generic lane available");

    const int64_t widths[] = {256, 1152, 2048};  // 1152 = 36 blocks of 32 -> tests 8/16-block tail!
    const int64_t rows[]   = {1, 17, 64};
    const int64_t ts[]     = {1, 7, 13};

    for (int64_t n_in : widths) {
        const size_t rb = q4::row_bytes(q4::T_Q4_0, n_in);
        for (int64_t n_out : rows) {
            std::vector<uint8_t> w(static_cast<size_t>(n_out) * rb);
            std::vector<float>   w_f32(static_cast<size_t>(n_out * n_in));
            for (int64_t r = 0; r < n_out; ++r) {
                std::vector<float> src(static_cast<size_t>(n_in));
                for (int64_t c = 0; c < n_in; ++c) {
                    src[static_cast<size_t>(c)] =
                        static_cast<float>(0.45 * unit_of(0x5140u + static_cast<uint64_t>(r) * 131ull, static_cast<size_t>(c)));
                }
                q4::quantize_row(q4::T_Q4_0, src.data(), w.data() + static_cast<size_t>(r) * rb, n_in);
                q4::dequantize_row(q4::T_Q4_0, w.data() + static_cast<size_t>(r) * rb,
                                   w_f32.data() + static_cast<size_t>(r * n_in), n_in);
            }
            cpu::wmat_view wv{};
            wv.data  = w.data();
            wv.type  = q4::T_Q4_0;
            wv.n_in  = n_in;
            wv.n_out = n_out;
            wv.rb    = rb;

            for (int64_t T : ts) {
                std::vector<float> x(static_cast<size_t>(T * n_in));
                for (int64_t i = 0; i < T * n_in; ++i) {
                    x[static_cast<size_t>(i)] = static_cast<float>(0.7 * unit_of(0xA11CEu + static_cast<uint64_t>(T), static_cast<size_t>(i)));
                }
                // Reference FP32 dequant + dot8
                std::vector<float> y_f32(static_cast<size_t>(T * n_out), 0.0f);
                for (int64_t t = 0; t < T; ++t) {
                    for (int64_t r = 0; r < n_out; ++r) {
                        y_f32[static_cast<size_t>(t * n_out + r)] =
                            scalar_dot8(w_f32.data() + static_cast<size_t>(r * n_in),
                                        x.data() + static_cast<size_t>(t * n_in), n_in);
                    }
                }
                std::vector<float> y_gen(static_cast<size_t>(T * n_out), 0.0f);
                if (T == 1) {
                    cpu::matvec(*gen, nullptr, wv, x.data(), y_gen.data());
                } else {
                    cpu::matmul(*gen, nullptr, wv, x.data(), n_in, T, y_gen.data(), n_out);
                }

                // Hybrid sprint scalar must be bit-identical to generic q4_cpu lane!
                std::vector<float> y_hs_sc(static_cast<size_t>(T * n_out), 0.0f);
                cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, T,
                                      y_hs_sc.data(), n_out, nullptr, cpu::SprintIsa::Scalar);
                const float d_gen_hs = max_abs_diff(y_gen.data(), y_hs_sc.data(), y_gen.size());
                if (d_gen_hs != 0.0f) {
                    require(false, "2: q4_cpu generic vs hybrid_gemm_q4_0 scalar mismatch n_in=" +
                                       std::to_string(n_in) + " n_out=" + std::to_string(n_out) +
                                       " T=" + std::to_string(T) + " max_abs=" + std::to_string(d_gen_hs));
                    return;
                }

                // Verify cosine accuracy vs FP32 dequantized dot product (for larger outputs).
                if (n_out >= 17) {
                    const double cos = cosine_sim(y_f32.data(), y_gen.data(), y_gen.size());
                    if (cos < 0.999) {
                        require(false, "2: Q4_0 cosine vs FP32 dequant too low: " + std::to_string(cos));
                        return;
                    }
                }

                // AVX2 bit-exact parity (both q4_cpu and hybrid_gemm_q4_0)
                if (avx2 != nullptr) {
                    std::vector<float> y_a2(static_cast<size_t>(T * n_out), 0.0f);
                    if (T == 1) cpu::matvec(*avx2, nullptr, wv, x.data(), y_a2.data());
                    else cpu::matmul(*avx2, nullptr, wv, x.data(), n_in, T, y_a2.data(), n_out);
                    if (std::memcmp(y_gen.data(), y_a2.data(), y_gen.size() * sizeof(float)) != 0) {
                        require(false, "2: q4_cpu avx2 not bit-identical to generic");
                        return;
                    }
                    std::vector<float> y_hs_a2(static_cast<size_t>(T * n_out), 0.0f);
                    cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, T,
                                          y_hs_a2.data(), n_out, nullptr, cpu::SprintIsa::Avx2);
                    if (std::memcmp(y_hs_sc.data(), y_hs_a2.data(), y_hs_sc.size() * sizeof(float)) != 0) {
                        require(false, "2: hybrid_gemm_q4_0 avx2 not bit-identical to scalar");
                        return;
                    }
                }

                // AVX-512 bit-exact parity (both q4_cpu and hybrid_gemm_q4_0)
                if (avx512 != nullptr) {
                    std::vector<float> y_a5(static_cast<size_t>(T * n_out), 0.0f);
                    if (T == 1) cpu::matvec(*avx512, nullptr, wv, x.data(), y_a5.data());
                    else cpu::matmul(*avx512, nullptr, wv, x.data(), n_in, T, y_a5.data(), n_out);
                    if (std::memcmp(y_gen.data(), y_a5.data(), y_gen.size() * sizeof(float)) != 0) {
                        require(false, "2: q4_cpu avx512 not bit-identical to generic");
                        return;
                    }
                    std::vector<float> y_hs_a5(static_cast<size_t>(T * n_out), 0.0f);
                    cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, T,
                                          y_hs_a5.data(), n_out, nullptr, cpu::SprintIsa::Avx512);
                    if (std::memcmp(y_hs_sc.data(), y_hs_a5.data(), y_hs_sc.size() * sizeof(float)) != 0) {
                        require(false, "2: hybrid_gemm_q4_0 avx512 not bit-identical to scalar");
                        return;
                    }
                }

                // Determinism across repeated hybrid_gemm(wmat_view) calls + multi-threaded pool.
                std::vector<float> y_det1(static_cast<size_t>(T * n_out), 0.0f);
                std::vector<float> y_det2(static_cast<size_t>(T * n_out), 0.0f);
                q4::thread_pool pool(2);
                cpu::hybrid_gemm(wv, x.data(), n_in, T, y_det1.data(), n_out, &pool);
                cpu::hybrid_gemm(wv, x.data(), n_in, T, y_det2.data(), n_out, &pool);
                if (std::memcmp(y_det1.data(), y_det2.data(), y_det1.size() * sizeof(float)) != 0 ||
                    std::memcmp(y_det1.data(), y_hs_sc.data(), y_det1.size() * sizeof(float)) != 0) {
                    require(false, "2: hybrid_gemm(T_Q4_0) multi-thread determinism mismatch");
                    return;
                }
            }
        }
    }
    require(true, "2: T_Q4_0 generic/AVX2/AVX-512 + hybrid_gemm_q4_0 bit-exact parity & determinism across shapes");

    // Edge inputs: unpadded final-row prefetch boundaries (544 cols = 17 blocks = 306 B; 1152 cols = 36 blocks = 648 B),
    // separate true binary32 subnormal (1e-40f, no NaN), and NaN propagation.
    {
        const int64_t pf_widths[] = {544, 1152};
        bool pf_ok = true;
        for (int64_t n_in : pf_widths) {
            const size_t rb = q4::row_bytes(q4::T_Q4_0, n_in);
            for (int64_t n_out : {int64_t{1}, int64_t{3}}) {
                // Exact tightly sized buffer with zero trailing padding after the final row.
                std::vector<uint8_t> w(static_cast<size_t>(n_out) * rb);
                for (int64_t r = 0; r < n_out; ++r) {
                    std::vector<float> src(static_cast<size_t>(n_in));
                    for (int64_t c = 0; c < n_in; ++c) {
                        src[static_cast<size_t>(c)] =
                            static_cast<float>(0.4 * unit_of(0x5440u + static_cast<uint64_t>(r * 19 + n_in), static_cast<size_t>(c)));
                    }
                    q4::quantize_row(q4::T_Q4_0, src.data(), w.data() + static_cast<size_t>(r) * rb, n_in);
                }
                std::vector<float> x(static_cast<size_t>(n_in));
                for (int64_t c = 0; c < n_in; ++c) {
                    x[static_cast<size_t>(c)] = static_cast<float>(0.6 * unit_of(0x9911u, static_cast<size_t>(c)));
                }
                std::vector<float> y_sc(static_cast<size_t>(n_out), 0.0f);
                cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_sc.data(), n_out, nullptr,
                                      cpu::SprintIsa::Scalar);
                if (avx2 != nullptr) {
                    std::vector<float> y_a2(static_cast<size_t>(n_out), 0.0f);
                    cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_a2.data(), n_out, nullptr,
                                          cpu::SprintIsa::Avx2);
                    if (std::memcmp(y_sc.data(), y_a2.data(), y_sc.size() * sizeof(float)) != 0) pf_ok = false;
                }
                if (avx512 != nullptr) {
                    std::vector<float> y_a5(static_cast<size_t>(n_out), 0.0f);
                    cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_a5.data(), n_out, nullptr,
                                          cpu::SprintIsa::Avx512);
                    if (std::memcmp(y_sc.data(), y_a5.data(), y_sc.size() * sizeof(float)) != 0) pf_ok = false;
                }
            }
        }
        require(pf_ok, "2: T_Q4_0 tightly packed unpadded 544-col and 1152-col final rows match bit-exact across ISAs");
    }
    {
        // Separate true binary32 subnormal (1e-40f < FLT_MIN ~ 1.175e-38f, NO NaN) must zero cleanly to 0.0f!
        const int64_t n_in = 128, n_out = 4;
        const size_t rb = q4::row_bytes(q4::T_Q4_0, n_in);
        std::vector<uint8_t> w(static_cast<size_t>(n_out) * rb);
        for (int64_t r = 0; r < n_out; ++r) {
            std::vector<float> src(static_cast<size_t>(n_in), 0.5f);
            q4::quantize_row(q4::T_Q4_0, src.data(), w.data() + static_cast<size_t>(r) * rb, n_in);
        }
        std::vector<float> x(static_cast<size_t>(n_in), 0.0f);
        x[0]  = 1e-40f;   // true IEEE-754 binary32 subnormal
        x[32] = -1e-40f;  // negative binary32 subnormal
        std::vector<float> y_sc(static_cast<size_t>(n_out), 1.0f);
        std::vector<float> y_auto(static_cast<size_t>(n_out), 1.0f);
        cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_sc.data(), n_out, nullptr,
                              cpu::SprintIsa::Scalar);
        cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_auto.data(), n_out, nullptr,
                              cpu::SprintIsa::Auto);
        bool subnorm_ok = true;
        for (int64_t r = 0; r < n_out; ++r) {
            if (!std::isfinite(y_sc[static_cast<size_t>(r)]) || y_sc[static_cast<size_t>(r)] != 0.0f ||
                !std::isfinite(y_auto[static_cast<size_t>(r)]) || y_auto[static_cast<size_t>(r)] != 0.0f) {
                subnorm_ok = false;
            }
        }
        if (avx2 != nullptr) {
            std::vector<float> y_a2(static_cast<size_t>(n_out), 1.0f);
            cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_a2.data(), n_out, nullptr,
                                  cpu::SprintIsa::Avx2);
            if (std::memcmp(y_sc.data(), y_a2.data(), y_sc.size() * sizeof(float)) != 0) subnorm_ok = false;
        }
        require(subnorm_ok, "2: T_Q4_0 true binary32 subnormal (1e-40f, no NaN) produces exact 0.0f across ISAs");
    }
    {
        const int64_t n_in = 128, n_out = 4;
        const size_t rb = q4::row_bytes(q4::T_Q4_0, n_in);
        std::vector<uint8_t> w(static_cast<size_t>(n_out) * rb, 0x77u);
        std::vector<float> x(static_cast<size_t>(n_in), 0.0f);
        x[0]  = 1e-35f;  // below k_act_tiny -> block 0 zeroed
        x[64] = std::numeric_limits<float>::quiet_NaN();
        std::vector<float> y_sc(static_cast<size_t>(n_out), 0.0f);
        std::vector<float> y_auto(static_cast<size_t>(n_out), 0.0f);
        cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_sc.data(), n_out, nullptr,
                              cpu::SprintIsa::Scalar);
        cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_auto.data(), n_out, nullptr,
                              cpu::SprintIsa::Auto);
        bool all_nan = true;
        for (int64_t r = 0; r < n_out; ++r) {
            if (!std::isnan(y_sc[static_cast<size_t>(r)]) || !std::isnan(y_auto[static_cast<size_t>(r)])) {
                all_nan = false;
            }
        }
        require(all_nan, "2: T_Q4_0 NaN propagation contract preserved identically across Scalar and Auto ISA");
    }

    // Throughput microbenchmark: Hy4.1 routed expert shape (2048 x 1536, T=1) vs old scalar dequant+dot8 fallback.
    {
        const int64_t n_in = 2048, n_out = 1536;
        const size_t rb = q4::row_bytes(q4::T_Q4_0, n_in);
        std::vector<uint8_t> w(static_cast<size_t>(n_out) * rb);
        std::vector<float> src(static_cast<size_t>(n_in));
        for (int64_t r = 0; r < n_out; ++r) {
            for (int64_t c = 0; c < n_in; ++c) {
                src[static_cast<size_t>(c)] = static_cast<float>(0.3 * unit_of(0xBEEFu + static_cast<uint64_t>(r), static_cast<size_t>(c)));
            }
            q4::quantize_row(q4::T_Q4_0, src.data(), w.data() + static_cast<size_t>(r) * rb, n_in);
        }
        std::vector<float> x(static_cast<size_t>(n_in));
        for (int64_t c = 0; c < n_in; ++c) {
            x[static_cast<size_t>(c)] = static_cast<float>(0.5 * unit_of(0xCAFEu, static_cast<size_t>(c)));
        }
        std::vector<float> y_old(static_cast<size_t>(n_out), 0.0f);
        std::vector<float> y_new(static_cast<size_t>(n_out), 0.0f);
        std::vector<float> dq(static_cast<size_t>(n_in), 0.0f);

        constexpr int kIters = 12;
        // Warmup
        for (int64_t r = 0; r < n_out; ++r) {
            q4::dequantize_row(q4::T_Q4_0, w.data() + static_cast<size_t>(r) * rb, dq.data(), n_in);
            y_old[static_cast<size_t>(r)] = scalar_dot8(dq.data(), x.data(), n_in);
        }
        cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_new.data(), n_out, nullptr,
                              cpu::SprintIsa::Auto);

        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            for (int64_t r = 0; r < n_out; ++r) {
                q4::dequantize_row(q4::T_Q4_0, w.data() + static_cast<size_t>(r) * rb, dq.data(), n_in);
                y_old[static_cast<size_t>(r)] = scalar_dot8(dq.data(), x.data(), n_in);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            cpu::hybrid_gemm_q4_0(w.data(), rb, n_in, n_out, x.data(), n_in, 1, y_new.data(), n_out, nullptr,
                                  cpu::SprintIsa::Auto);
        }
        const auto t2 = std::chrono::steady_clock::now();

        const double old_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
        const double new_ms  = std::chrono::duration<double, std::milli>(t2 - t1).count() / kIters;
        const double speedup = (new_ms > 0.0) ? (old_ms / new_ms) : 0.0;
        const double cos     = cosine_sim(y_old.data(), y_new.data(), y_old.size());
        const double gbps    = (static_cast<double>(w.size()) / (1024.0 * 1024.0 * 1024.0)) / (new_ms / 1000.0);
        const cpu::SprintIsa eff = cpu::resolve_sprint_isa(cpu::SprintIsa::Auto);
        std::printf("INFO: T_Q4_0 2048x1536 T=1 microbench (1-thread, isa=%s): old_scalar=%.3f ms, simd=%.3f ms, speedup=%.2fx, bw=%.2f GiB/s, cos=%.6f\n",
                    cpu::sprint_isa_name(eff), old_ms, new_ms, speedup, gbps, cos);
        require(cos > 0.999, "2: microbench Q4_0 cosine > 0.999 vs FP32 dequant");
        if (eff != cpu::SprintIsa::Scalar) {
            require(speedup > 1.5, "2: T_Q4_0 SIMD microbench speedup > 1.5x vs scalar fallback");
        }
    }
}

// -----------------------------------------------------------------------------
// Test 3A: Hetero nested-bracket lead-helper[head=tail](...) parsing
// -----------------------------------------------------------------------------
void test_hetero_lead_helper_nested_bracket_parse() {
    using namespace maya::exec;

    EffectiveExecutionPlan planned;
    planned.backend        = "cuda";
    planned.gpu_count      = 2;
    planned.n_ctx          = 4096;
    planned.kv_resident    = 0;
    planned.kv_tail_tokens = 0;
    planned.kv_k_type      = "q8";
    planned.kv_v_type      = "q8";
    planned.kv_explicit    = true;
    planned.batch_seq_max  = 1;
    planned.prefill_ubatch = 0;
    planned.loaded_runtime = "cuda-12";
    CalibrationDeviceIdentity d0;
    d0.index = 0; d0.backend = "cuda"; d0.name = "GPU-24G"; d0.arch = "sm_86"; d0.mem_total = 24ull << 30;
    CalibrationDeviceIdentity d1;
    d1.index = 1; d1.backend = "cuda"; d1.name = "GPU-16G"; d1.arch = "sm_120"; d1.mem_total = 16ull << 30;
    planned.devices      = {d0, d1};
    planned.layer_counts = {32, 10};

    // Exact nested-bracket hetero_3090_5060ti split summary that previously failed closed to spec=off.
    q4::backend_info bi{};
    bi.name      = "cuda";
    bi.gpus      = 2;
    bi.n_ctx     = 4096;
    bi.n_seq_max = 1;
    bi.kv_type   = "q8";
    bi.mtp       = true;
    bi.description =
        "module hy4 (hy_v4_flash, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[head=tail](lead=gpu0:32L[embed+kv,15.2GiB/22.8GiB,936GB/s], "
        "helper=gpu1:10L[8.4GiB/14.9GiB,448GB/s])] exec=lead-helper-pipeline]";

    const auto obs = extract_observed_execution_plan(bi, "cuda-12", 0, 0, true);
    std::string why;
    const bool ok = reconcile_execution_plans(planned, obs, why);
    require(obs.module_split_parse_error.empty(),
            "3A: lead-helper[head=tail](...) parses with zero parse_error (got: " + obs.module_split_parse_error + ")");
    require(obs.module_observed_ordinals == std::vector<int>({0, 1}) &&
                obs.layer_counts == std::vector<int>({32, 10}),
            "3A: lead-helper[head=tail](...) extracts exact ordinals {0,1} and layer counts {32,10}");
    require(ok, "3A: lead-helper[head=tail](...) reconciles cleanly (no fail-closed spec=off): " + why);

    // Reordered lead=gpu1, helper=gpu0 with devs=[0,1] + head=lead.
    {
        q4::backend_info bi_rev = bi;
        bi_rev.description =
            "module hy4 (hy_v4_flash, 42 layers) on 2 cuda GPUs "
            "[devs=[0,1] split=[lead-helper[head=lead](lead=gpu1:32L[embed+head+kv,15.0GiB/22.0GiB,900GB/s], "
            "helper=gpu0:10L[8.0GiB/14.5GiB,448GB/s])] exec=lead-helper-pipeline]";
        const auto obs_rev = extract_observed_execution_plan(bi_rev, "cuda-12", 0, 0, true);
        require(obs_rev.module_split_parse_error.empty() &&
                    obs_rev.layer_counts == std::vector<int>({32, 10}),
                "3A: lead-helper[head=lead](lead=gpu1, helper=gpu0) parses cleanly");
    }

    // 3-GPU lead-helper with helper_tp=2(gpu1+gpu2) and nested multi_gpu_plan reason format + fallback descriptions.
    {
        q4::backend_info bi_tp = bi;
        bi_tp.gpus = 3;
        bi_tp.description =
            "module ds4 (deepseek41, 40 layers) on 3 cuda GPUs "
            "[devs=[0,1,2] split=[lead-helper[head=lead,ds4_rhelper_tp=2(auto(tp=2,sm_120))]"
            "(lead=gpu0:30L[embed+head+kv,14.0GiB/22.0GiB,900GB/s], "
            "helper_tp=2(gpu1+gpu2):10L[10.0GiB/28.0GiB,896GB/s])] exec=lead-helper-tp]";
        const auto obs_tp = extract_observed_execution_plan(bi_tp, "cuda-12", 0, 0, true);
        require(obs_tp.module_split_parse_error.empty() &&
                    obs_tp.module_observed_ordinals == std::vector<int>({0, 1, 2}) &&
                    obs_tp.layer_counts == std::vector<int>({30, 10}),
                "3A: lead-helper with helper_tp=2(gpu1+gpu2) and nested reason parses cleanly");

        q4::backend_info bi_fb = bi;
        bi_fb.description =
            "module ds4 (deepseek41, 42 layers) on 2 cuda GPUs "
            "[devs=[0,1] split=[lead-helper[head=tail,ds4_rhelper_tp=fallback(auto_need>=2,have=1)]"
            "(lead=gpu0:32L[embed+kv,15.2GiB/22.8GiB,936GB/s], "
            "helper=gpu1:10L[8.4GiB/14.9GiB,448GB/s])] exec=lead-helper-pipeline]";
        const auto obs_fb = extract_observed_execution_plan(bi_fb, "cuda-12", 0, 0, true);
        std::string why_fb;
        const bool ok_fb = reconcile_execution_plans(planned, obs_fb, why_fb);
        require(obs_fb.module_split_parse_error.empty() && ok_fb,
                "3A: lead-helper valid ds4_rhelper_tp=fallback(...) description parses and reconciles cleanly");
    }

    // Negative controls: mismatched device set, duplicate device, unbalanced bracket, 0L, invalid placement
    // header (head=bogus, malformed metadata token, helper TP degree mismatch, fallback/active conflict) MUST fail closed!
    const char *bad_descs[] = {
        "module hy4 (hy_v4_flash, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[head=tail](lead=gpu0:32L[embed+kv], helper=gpu2:10L[8GiB])] exec=gpu]",
        "module hy4 (hy_v4_flash, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[head=tail](lead=gpu0:32L[embed+kv], helper=gpu0:10L[8GiB])] exec=gpu]",
        "module hy4 (hy_v4_flash, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[head=tail](lead=gpu0:32L[embed+kv, helper=gpu1:10L[8GiB])] exec=gpu]",
        "module hy4 (hy_v4_flash, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[head=tail](lead=gpu0:0L[embed+kv], helper=gpu1:42L[8GiB])] exec=gpu]",
        "module hy4 (hy_v4_flash, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[](lead=gpu0:32L[embed+kv], helper=gpu1:10L[8GiB])] exec=gpu]",
        "module hy4 (hy_v4_flash, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[head=bogus](lead=gpu0:32L[embed+kv], helper=gpu1:10L[8GiB])] exec=gpu]",
        "module hy4 (hy_v4_flash, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[head=tail,bogus=1](lead=gpu0:32L[embed+kv], helper=gpu1:10L[8GiB])] exec=gpu]",
        "module ds4 (deepseek41, 40 layers) on 3 cuda GPUs "
        "[devs=[0,1,2] split=[lead-helper[head=lead,ds4_rhelper_tp=4(auto)]"
        "(lead=gpu0:30L[embed+head+kv], helper_tp=2(gpu1+gpu2):10L[10GiB])] exec=lead-helper-tp]",
        "module ds4 (deepseek41, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[head=lead,ds4_rhelper_tp=2(auto)]"
        "(lead=gpu0:32L[embed+head+kv], helper=gpu1:10L[8GiB])] exec=lead-helper-pipeline]",
        "module ds4 (deepseek41, 40 layers) on 3 cuda GPUs "
        "[devs=[0,1,2] split=[lead-helper[head=lead,ds4_rhelper_tp=fallback(no_helpers)]"
        "(lead=gpu0:30L[embed+head+kv], helper_tp=2(gpu1+gpu2):10L[10GiB])] exec=lead-helper-tp]",
        "module ds4 (deepseek41, 42 layers) on 2 cuda GPUs "
        "[devs=[0,1] split=[lead-helper[head=lead,ds4_rhelper_tp=1(auto)]"
        "(lead=gpu0:32L[embed+head+kv], helper=gpu1:10L[8GiB])] exec=lead-helper-pipeline]",
    };
    for (size_t idx = 0; idx < sizeof(bad_descs) / sizeof(bad_descs[0]); ++idx) {
        q4::backend_info b = bi;
        b.description = bad_descs[idx];
        const auto ob = extract_observed_execution_plan(b, "cuda-12", 0, 0, true);
        std::string w;
        const auto out = reconcile_execution_plans_ex(planned, ob, w);
        require(!ob.module_split_parse_error.empty() && out == PlanReconcileOutcome::mismatch,
                "3A: malformed/mismatched lead-helper case #" + std::to_string(idx) + " fails closed as mismatch");
    }
}

// -----------------------------------------------------------------------------
// Test 4: DS4 EXL3 dynamic promotion, concurrent eager cold store, 4x chunk-4096 headroom
// -----------------------------------------------------------------------------
void test_ds4_exl3_promos_cold_store_and_4x_budget() {
    using namespace maya::policy;

    // 4a. Dynamic promotion budget: RC3 per-layer (statics, recent) hysteresis policy + global step_cap.
    //     - T == 1 decode: bounded by DS4_RECENT_FILLS (default 1) and n_recent.
    //     - T < 64 warmup prompts: strictly 0 so warmup never flushes pre-seeded profile experts.
    //     - T >= 64 prompts: bounded by min(n_recent / 2, 8).
    //     - Repeatable mode: strictly 0 across all token counts.
    require(ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/1u, /*tp_on=*/false) == 1u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/1u, /*tp_on=*/true) == 1u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/1u, /*tp_on=*/true, /*n_recent=*/32u, /*decode_fills=*/2u) == 2u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/1u, /*tp_on=*/true, /*n_recent=*/1u, /*decode_fills=*/2u) == 1u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/1u, /*tp_on=*/true, /*n_recent=*/0u) == 0u,
            "4a: DS4 EXL3 T=1 decode max_layer_promos enforces default DS4_RECENT_FILLS=1 and explicit overrides bounded by n_recent");
    {
        ScopedEnv e_w1("MAYA_DS4_RECENT_WIN", nullptr);
        ScopedEnv e_w2("DS4_RECENT_WIN", nullptr);
        ScopedEnv e_n1("MAYA_DS4_RECENT_NEED", nullptr);
        ScopedEnv e_n2("DS4_RECENT_NEED", nullptr);
        ScopedEnv e_f1("MAYA_DS4_RECENT_FILLS", nullptr);
        ScopedEnv e_f2("DS4_RECENT_FILLS", nullptr);
        ScopedEnv e_s1("MAYA_DS4_RECENT_STEP_CAP", nullptr);
        ScopedEnv e_s2("DS4_RECENT_STEP_CAP", nullptr);
        ScopedEnv e_pw1("MAYA_DS4_PREFILL_WARM_RECENT", nullptr);
        ScopedEnv e_pw2("DS4_PREFILL_WARM_RECENT", nullptr);
        require(resolve_ds4_recent_win() == 8u &&
                    resolve_ds4_recent_need() == 2u &&
                    resolve_ds4_recent_fills() == 1u &&
                    resolve_ds4_recent_step_cap() == 4u &&
                    resolve_ds4_prefill_warm_recent() == 0u,
                "4a: DS4_RECENT policy defaults tuned to WIN=8, NEED=2, FILLS=1, STEP_CAP=4, PREFILL_WARM=0");
        require(resolve_ds4_recent_win("12") == 12u &&
                    resolve_ds4_recent_need("3") == 3u &&
                    resolve_ds4_recent_fills("2") == 2u &&
                    resolve_ds4_recent_step_cap("0") == 0u &&
                    resolve_ds4_recent_step_cap("12") == 12u &&
                    resolve_ds4_recent_step_cap("999") == 256u &&
                    resolve_ds4_recent_step_cap("bad") == 4u &&
                    resolve_ds4_prefill_warm_recent("0") == 0u &&
                    resolve_ds4_prefill_warm_recent("12") == 12u &&
                    resolve_ds4_prefill_warm_recent("99") == 32u &&
                    resolve_ds4_prefill_warm_recent("bad") == 0u,
                "4a: DS4_RECENT & PREFILL_WARM resolvers parse overrides, clamp bounds, and treat 0 as off/unlimited");
        {
            ScopedEnv e_sc_legacy("DS4_RECENT_STEP_CAP", "9");
            require(resolve_ds4_recent_step_cap() == 9u,
                    "4a: DS4_RECENT_STEP_CAP env override resolves cleanly");
            ScopedEnv e_sc_maya("MAYA_DS4_RECENT_STEP_CAP", "0");
            require(resolve_ds4_recent_step_cap() == 0u,
                    "4a: MAYA_DS4_RECENT_STEP_CAP takes precedence and 0 disables global cap");
            ScopedEnv e_pw_legacy("DS4_PREFILL_WARM_RECENT", "6");
            require(resolve_ds4_prefill_warm_recent() == 6u,
                    "4a: DS4_PREFILL_WARM_RECENT env override resolves cleanly");
            ScopedEnv e_pw_maya("MAYA_DS4_PREFILL_WARM_RECENT", "0");
            require(resolve_ds4_prefill_warm_recent() == 0u,
                    "4a: MAYA_DS4_PREFILL_WARM_RECENT takes precedence and 0 disables prefill warmup");
        }
    }
    // 4a-pass2-numa: Per-NUMA-node zero-swap Pass-2 headroom guard (never sums across nodes!).
    {
        constexpr uint64_t kG = 1ull << 30;
        const uint64_t ram_247g = 247ull * kG;
        require(compute_ds4_pass2_per_node_margin(ram_247g, 2) == 8ull * kG &&
                    compute_ds4_pass2_per_node_margin(32ull * kG, 2) == 8ull * kG &&
                    compute_ds4_pass2_per_node_margin(16ull * kG, 1) == 4ull * kG,
                "4a-pass2-numa: compute_ds4_pass2_per_node_margin enforces 8 GiB/node on >=64 GiB hosts");

        // Asymmetric hot-node trap: Node 0 has 60 GiB free, Node 1 has 6 GiB free + 1 GiB file
        // (6.7 GiB < 1 GiB + 8 GiB = 9 GiB). Summed check would pass (66.7 >= 18), per-node MUST reject!
        std::vector<uint64_t> reclaim_req;
        const std::vector<q4::os::numa_node_mem> asym_fail = {{60ull * kG, 0ull}, {6ull * kG, 1ull * kG}};
        const std::vector<uint64_t> batch_1g_1g            = {1ull * kG, 1ull * kG};
        require(!ds4_pass2_per_node_headroom_ok(asym_fail, batch_1g_1g, ram_247g, &reclaim_req),
                "4a-pass2-numa: asymmetric hot NUMA node (6.7 GiB < 9 GiB) is strictly rejected despite 60 GiB on Node 0");

        // Balanced nodes comfortably above 8 GiB + 1 GiB -> passes with 0 reclaim needed.
        const std::vector<q4::os::numa_node_mem> bal_ok = {{12ull * kG, 0ull}, {12ull * kG, 0ull}};
        require(ds4_pass2_per_node_headroom_ok(bal_ok, batch_1g_1g, ram_247g, &reclaim_req) &&
                    reclaim_req.size() == 2u && reclaim_req[0] == 0ull && reclaim_req[1] == 0ull,
                "4a-pass2-numa: balanced nodes >= 9 GiB free pass with 0 file-cache reclaim");

        // Node 1 relies on clean file cache at 0.7 factor: 4 + 0.7*8 = 9.6 GiB >= 9 GiB -> passes with 5 GiB reclaim.
        const std::vector<q4::os::numa_node_mem> cache_ok = {{12ull * kG, 0ull}, {4ull * kG, 8ull * kG}};
        require(ds4_pass2_per_node_headroom_ok(cache_ok, batch_1g_1g, ram_247g, &reclaim_req) &&
                    reclaim_req.size() == 2u && reclaim_req[0] == 0ull && reclaim_req[1] == 5ull * kG,
                "4a-pass2-numa: node satisfied by 0.7x clean file cache passes and reports exact reclaim need");

        // Node 1 clean file cache insufficient at 0.7 factor: 4 + 0.7*6 = 8.2 GiB < 9 GiB -> rejects!
        const std::vector<q4::os::numa_node_mem> cache_short = {{12ull * kG, 0ull}, {4ull * kG, 6ull * kG}};
        require(!ds4_pass2_per_node_headroom_ok(cache_short, batch_1g_1g, ram_247g, &reclaim_req),
                "4a-pass2-numa: node below 9 GiB at 0.7x clean file cache factor is rejected");
    }
    // 4a-consensus: Direct unit test of Ds4TpConsensusT1::exchange bitmask AND and exception-safe abort.
    {
        maya::exec::TpWorkerPool cpool;
        {
            maya::e2e::Ds4TpConsensusT1 cons{};
            const uint32_t masks[4] = {0b1111u, 0b1011u, 0b1101u, 0b1110u};
            uint32_t out_masks[4]   = {0u, 0u, 0u, 0u};
            cpool.run(4u, [&](size_t r) {
                out_masks[r] = cons.exchange(masks[r], 4u, 5000ull);
            });
            require(out_masks[0] == 0b1000u && out_masks[1] == 0b1000u &&
                        out_masks[2] == 0b1000u && out_masks[3] == 0b1000u,
                    "4a-consensus: Ds4TpConsensusT1::exchange computes exact bitwise AND across all 4 ranks");
        }
        for (size_t fail_rank : {size_t(0), size_t(2)}) {
            maya::e2e::Ds4TpConsensusT1 cons{};
            bool threw = false;
            const auto t0 = std::chrono::steady_clock::now();
            try {
                cpool.run(4u, [&](size_t r) {
                    struct AbortGuard {
                        maya::e2e::Ds4TpConsensusT1 *c = nullptr;
                        bool                         ok = false;
                        ~AbortGuard() noexcept {
                            if (!ok && c) c->aborted.store(1, std::memory_order_release);
                        }
                    } abort_g{&cons, false};
                    if (r == fail_rank) {
                        throw std::runtime_error("injected consensus rank failure");
                    }
                    (void) cons.exchange(0xffu, 4u, 5000ull);
                    abort_g.ok = true;
                });
            } catch (const std::exception &) {
                threw = true;
            }
            const auto elapsed_ms =
                std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            require(threw && elapsed_ms < 2000,
                    "4a-consensus: Ds4TpConsensusT1::exchange never deadlocks when rank " +
                        std::to_string(fail_rank) + " throws (elapsed=" + std::to_string(elapsed_ms) + "ms)");
        }
    }
    require(ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/4u, /*tp_on=*/true) == 0u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/8u, /*tp_on=*/true) == 0u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/15u, /*tp_on=*/false) == 0u,
            "4a: DS4 EXL3 tiny verify windows (1 < T < 16) strictly allow 0 promotions");
    require(ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/16u, /*tp_on=*/true, /*n_recent=*/32u) == 0u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/64u, /*tp_on=*/true, /*n_recent=*/32u) == 0u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/512u, /*tp_on=*/true, /*n_recent=*/32u) == 0u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/16u, /*tp_on=*/true, /*n_recent=*/32u, 1u, 8u) == 8u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/64u, /*tp_on=*/true, /*n_recent=*/32u, 1u, 8u) == 8u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/512u, /*tp_on=*/true, /*n_recent=*/32u, 1u, 8u) == 8u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/false, /*count=*/512u, /*tp_on=*/false, /*n_recent=*/6u, 1u, 8u) == 3u,
            "4a: DS4 EXL3 T>=16 prompts default to 0 (off) and bound opt-in warmup to min(n_recent / 2, prefill_warm_cap)");
    require(ds4_exl3_decode_max_layer_promos(/*repeatable=*/true, /*count=*/1u, /*tp_on=*/false) == 0u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/true, /*count=*/128u, /*tp_on=*/true) == 0u &&
                ds4_exl3_decode_max_layer_promos(/*repeatable=*/true, /*count=*/512u, /*tp_on=*/true) == 0u,
            "4a: DS4 EXL3 max_layer_promos is strictly 0 across all token counts in repeatable mode");

    // Part I (Policy): 43-layer raw profile (66,048 B), maya-ds4/expert-profile.bin discovery,
    // per-byte `share / unit_bytes` pricing (3-bpw vs 4-bpw), and (statics, recent) pool split.
    {
        const std::filesystem::path prof_dir =
            std::filesystem::temp_directory_path() /
            ("maya_p6_rc3_prof_" + std::to_string(reinterpret_cast<uintptr_t>(&prof_dir)));
        std::error_code ec;
        std::filesystem::remove_all(prof_dir, ec);
        std::filesystem::create_directories(prof_dir / "maya-ds4");
        struct DirGuard {
            std::filesystem::path p;
            ~DirGuard() {
                std::error_code e;
                std::filesystem::remove_all(p, e);
            }
        } dg{prof_dir};

        constexpr uint32_t kTrunkL = 40u, kFileL = 43u, kNE = 384u;
        std::vector<uint32_t> raw43(static_cast<size_t>(kFileL) * kNE, 1u);
        for (uint32_t il = 0u; il < kTrunkL; ++il) {
            raw43[static_cast<size_t>(il) * kNE + 7u]  = 5000u + il * 10u;
            raw43[static_cast<size_t>(il) * kNE + 42u] = 2500u + il * 5u;
        }
        for (uint32_t il = kTrunkL; il < kFileL; ++il) {
            raw43[static_cast<size_t>(il) * kNE + 0u] = 999999u;  // MTP sentinel rows
        }
        const std::filesystem::path sub_prof  = prof_dir / "maya-ds4" / "expert-profile.bin";
        const std::filesystem::path root_prof = prof_dir / "expert-profile.bin";
        const std::filesystem::path ds4_prof  = prof_dir / "expert-profile-ds4.bin";
        {
            std::ofstream f(sub_prof, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char *>(raw43.data()),
                    static_cast<std::streamsize>(raw43.size() * sizeof(uint32_t)));
        }
        require(std::filesystem::file_size(sub_prof) == 66048u,
                "Part I1: 43x384 raw profile file is exact 66,048 bytes");
        {
            std::vector<uint32_t> root_dummy(static_cast<size_t>(kTrunkL) * kNE, 7u);
            std::ofstream f1(root_prof, std::ios::binary | std::ios::trunc);
            f1.write(reinterpret_cast<const char *>(root_dummy.data()),
                     static_cast<std::streamsize>(root_dummy.size() * sizeof(uint32_t)));
            std::ofstream f2(ds4_prof, std::ios::binary | std::ios::trunc);
            f2.write(reinterpret_cast<const char *>(root_dummy.data()),
                     static_cast<std::streamsize>(root_dummy.size() * sizeof(uint32_t)));
        }

        // Discovery prefers <model>/maya-ds4/expert-profile.bin when MAYA_PROFILE_RESET is unset,
        // and skips all model-dir sidecars when MAYA_PROFILE_RESET=1.
        {
            ScopedEnv e_p1("MAYA_Q4_EXPERT_PROFILE", nullptr);
            ScopedEnv e_p2("MAYA_DS4_EXPERT_PROFILE", nullptr);
            ScopedEnv e_rst("MAYA_PROFILE_RESET", nullptr);
            const std::string found = find_ds4_expert_profile(prof_dir.string(), "", "/nonexistent/exe");
            require(std::filesystem::path(found) == sub_prof,
                    "Part I1: find_ds4_expert_profile discovers <model>/maya-ds4/expert-profile.bin before root sidecars");

            Ds4ExpertProfile loaded{};
            require(load_ds4_expert_profile_file(found, kTrunkL, kNE, loaded) && loaded.valid() &&
                        loaded.n_layers == kTrunkL && loaded.n_experts == kNE &&
                        loaded.count_at(0u, 7u) == 5000ull && loaded.count_at(39u, 7u) == 5390ull &&
                        loaded.count_at(20u, 42u) == 2600ull,
                    "Part I1: 66,048 B 43-layer raw profile loads first 40 trunk rows cleanly");

            // Negative controls: misaligned (+4 B) and truncated (39 rows) raw files rejected.
            const std::filesystem::path bad_align = prof_dir / "bad_align.bin";
            const std::filesystem::path bad_short = prof_dir / "bad_short.bin";
            {
                std::ofstream fa(bad_align, std::ios::binary | std::ios::trunc);
                fa.write(reinterpret_cast<const char *>(raw43.data()),
                         static_cast<std::streamsize>(raw43.size() * sizeof(uint32_t)));
                uint32_t extra = 0u;
                fa.write(reinterpret_cast<const char *>(&extra), sizeof(extra));
                std::ofstream fs(bad_short, std::ios::binary | std::ios::trunc);
                fs.write(reinterpret_cast<const char *>(raw43.data()),
                         static_cast<std::streamsize>(39u * kNE * sizeof(uint32_t)));
            }
            Ds4ExpertProfile bad_out{};
            require(!load_ds4_expert_profile_file(bad_align.string(), kTrunkL, kNE, bad_out) &&
                        !load_ds4_expert_profile_file(bad_short.string(), kTrunkL, kNE, bad_out),
                    "Part I1: misaligned and truncated raw profile binaries are rejected");
        }
        {
            ScopedEnv e_p1("MAYA_Q4_EXPERT_PROFILE", nullptr);
            ScopedEnv e_p2("MAYA_DS4_EXPERT_PROFILE", nullptr);
            ScopedEnv e_rst("MAYA_PROFILE_RESET", "1");
            const std::string found_rst = find_ds4_expert_profile(prof_dir.string(), "", "/nonexistent/exe");
            require(found_rst != sub_prof.string() && found_rst != root_prof.string() &&
                        found_rst != ds4_prof.string(),
                    "Part I1: MAYA_PROFILE_RESET=1 skips maya-ds4/expert-profile.bin and root sidecars");
        }

        // Part I2 (Policy): Per-byte `share / unit_bytes` pricing gives cheaper 3-bpw layers strictly
        // more slots than 4-bpw layers at identical share distributions.
        {
            Ds4ExpertProfile p4{};
            p4.n_layers  = 4u;
            p4.n_experts = 64u;
            p4.counts.assign(4u * 64u, 0ull);
            for (uint32_t il = 0u; il < 4u; ++il) {
                for (uint32_t e = 0u; e < 64u; ++e) {
                    // Identical smooth Zipf-like counts across all 4 layers.
                    p4.counts[static_cast<size_t>(il) * 64u + e] = 10000ull / (static_cast<uint64_t>(e) + 4ull);
                }
            }
            constexpr uint64_t kU4 = 4951040ull;  // 4-bpw outer layers (0, 3)
            constexpr uint64_t kU3 = 3722240ull;  // 3-bpw middle layers (1, 2)
            const std::vector<uint64_t> units_u64 = {kU4, kU3, kU3, kU4};
            const std::vector<double>   units_dbl = {static_cast<double>(kU4), static_cast<double>(kU3),
                                                     static_cast<double>(kU3), static_cast<double>(kU4)};
            const uint64_t byte_budget = 40ull * kU4;  // enough for 40 4-bpw slots or >45 mixed slots
            const auto quotas = plan_ds4_exl3_layer_slots(&p4, 0u, 4u, 64u, units_u64, byte_budget);
            uint64_t used_b   = 0ull;
            for (size_t i = 0u; i < 4u; ++i) used_b += static_cast<uint64_t>(quotas[i]) * units_u64[i];
            require(quotas.size() == 4u && used_b <= byte_budget &&
                        quotas[1] > quotas[0] && quotas[2] > quotas[3] &&
                        (quotas[0] + quotas[1] + quotas[2] + quotas[3]) > 40u,
                    "Part I2: plan_ds4_exl3_layer_slots gives 3-bpw layers strictly more slots than 4-bpw at identical share"
                    " (q=[" + std::to_string(quotas[0]) + "," + std::to_string(quotas[1]) + "," +
                    std::to_string(quotas[2]) + "," + std::to_string(quotas[3]) + "])");

            const auto ranked = rank_ds4_exl3_hot_experts(&p4, 0u, 4u, 64u, /*total_slots=*/80u, 1u, 0u, &units_dbl);
            uint32_t cnt[4]   = {0, 0, 0, 0};
            for (const auto &ch : ranked) ++cnt[ch.layer];
            require(ranked.size() == 80u && cnt[1] > cnt[0] && cnt[2] > cnt[3],
                    "Part I2: rank_ds4_exl3_hot_experts(..., &layer_unit_bytes) prices marginal share/unit_bytes");

            // (statics, recent) split invariants.
            const auto sp_rep  = compute_ds4_layer_pool_split(60u, 384u, /*repeatable=*/true, 32u);
            const auto sp_full = compute_ds4_layer_pool_split(384u, 384u, /*repeatable=*/false, 32u);
            const auto sp_one  = compute_ds4_layer_pool_split(1u, 384u, /*repeatable=*/false, 32u);
            const auto sp_big  = compute_ds4_layer_pool_split(60u, 384u, /*repeatable=*/false, 32u);
            const auto sp_edge = compute_ds4_layer_pool_split(34u, 384u, /*repeatable=*/false, 32u);
            const auto sp_mid  = compute_ds4_layer_pool_split(10u, 384u, /*repeatable=*/false, 32u);
            const auto sp_two  = compute_ds4_layer_pool_split(2u, 8u, /*repeatable=*/false, 32u);
            require(sp_rep.statics == 60u && sp_rep.recent == 0u &&
                        sp_full.statics == 384u && sp_full.recent == 0u &&
                        sp_one.statics == 1u && sp_one.recent == 0u &&
                        sp_big.statics == 28u && sp_big.recent == 32u &&
                        sp_edge.statics == 2u && sp_edge.recent == 32u &&
                        sp_mid.statics == 5u && sp_mid.recent == 5u &&
                        sp_two.statics == 1u && sp_two.recent == 1u,
                    "Part I2: compute_ds4_layer_pool_split enforces exact (statics, recent) partition rules");
        }
    }

    // 4b. Concurrent TSan-clean Exl3NumaColdStore eager pre-population + budget bound + zero MADV_DONTNEED damage.
    {
        constexpr uint32_t kNL = 4u, kNE = 8u, kIn = 64u, kOut = 64u, kK2 = 4u;
        const size_t tr_b = static_cast<size_t>(kIn / 16u) * (kOut / 16u) * (4u * kK2) * sizeof(uint32_t);
        std::vector<uint8_t>  src_tr(tr_b * kNE);
        std::vector<uint16_t> src_suh(kIn * kNE);
        std::vector<uint16_t> src_svh(kOut * kNE);
        for (size_t i = 0; i < src_tr.size(); ++i) src_tr[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xffu);
        for (size_t i = 0; i < src_suh.size(); ++i) src_suh[i] = static_cast<uint16_t>(0x3c00u);
        for (size_t i = 0; i < src_svh.size(); ++i) src_svh[i] = static_cast<uint16_t>(0x3c00u);
        const std::vector<uint8_t> src_tr_snapshot = src_tr;

        maya::exec::ExpertWorkerPool wpool(4);
        maya::exec::Exl3NumaColdStore store(kNL, kNE, /*numa_nodes=*/2, /*budget_bytes=*/32ull << 20);

        auto build_layer_specs = [&]() {
            std::vector<maya::exec::Exl3ColdExpertSpec> specs;
            specs.reserve(kNE);
            for (uint32_t e = 0u; e < kNE; ++e) {
                maya::exec::Exl3ColdExpertSpec sp{};
                sp.expert_id = e;
                const uint8_t  *tp = src_tr.data() + static_cast<size_t>(e) * tr_b;
                const uint16_t *up = src_suh.data() + static_cast<size_t>(e) * kIn;
                const uint16_t *vp = src_svh.data() + static_cast<size_t>(e) * kOut;
                sp.w1 = {tp, up, vp, kIn, kOut, kK2, 0u};
                sp.w3 = {tp, up, vp, kIn, kOut, kK2, 0u};
                sp.w2 = {tp, up, vp, kIn, kOut, kK2, 0u};
                specs.push_back(sp);
            }
            return specs;
        };

        // Hammer ensure_layer_experts concurrently from 4 threads sharing the single ExpertWorkerPool (TSan test!).
        std::vector<std::thread> ths;
        for (int tid = 0; tid < 4; ++tid) {
            ths.emplace_back([&, tid]() {
                const auto specs = build_layer_specs();
                for (uint32_t il = 0u; il < kNL; ++il) {
                    const uint32_t layer = (il + static_cast<uint32_t>(tid)) % kNL;
                    (void) store.ensure_layer_experts(layer, specs, &wpool, /*release_mmap_pages=*/false);
                }
            });
        }
        for (auto &th : ths) th.join();

        require(store.stored_experts() == static_cast<uint64_t>(kNL * kNE),
                "4b: concurrent eager Exl3NumaColdStore populated all 32 cold experts cleanly");
        require(src_tr == src_tr_snapshot,
                "4b: release_mmap_pages=false leaves active anonymous RAM source bytes untouched (no MADV_DONTNEED wipe)");

        // Verify tight RAM budget stops cleanly without crash or over-budget allocation.
        maya::exec::Exl3NumaColdStore tiny_store(kNL, kNE, /*numa_nodes=*/1, /*budget_bytes=*/16384u);
        const auto specs = build_layer_specs();
        (void) tiny_store.ensure_layer_experts(0u, specs, &wpool, /*release_mmap_pages=*/false);
        require(tiny_store.used_bytes() <= tiny_store.budget_bytes(),
                "4b: Exl3NumaColdStore respects tight host RAM budget with safe fallback");
    }

    // 4c. 4x multi-GPU --prefill-chunk 4096 VRAM budget calculation.
    {
        const uint64_t vram_16g = 16ull << 30;
        const uint64_t vram_80g = 80ull << 30;
        require(resolve_ds4_exl3_scratch_chunk(4096u, vram_16g, 4u) == 1024u,
                "4c: 4x 16 GiB caps DS4 EXL3 internal scratch chunk 4096 -> 1024");
        require(resolve_ds4_exl3_scratch_chunk(1024u, vram_16g, 2u) == 1024u,
                "4c: 2x 16 GiB preserves --prefill-chunk 1024 unchanged");
        require(resolve_ds4_exl3_scratch_chunk(4096u, vram_80g, 4u) == 4096u,
                "4c: 80 GiB GPU keeps full --prefill-chunk 4096 uncapped");

        Ds4Exl3HeadroomInputs in_old{};
        in_old.planned_max_context  = 32768u;
        in_old.prefill_chunk        = 4096u;
        in_old.tp_degree            = 4u;
        in_old.n_embd               = 5120u;
        in_old.n_head_local         = 16u;
        in_old.head_dim             = 512u;
        in_old.hc_mult              = 4u;
        in_old.q_lora_rank          = 1280u;
        in_old.out_groups_local     = 2u;
        in_old.out_lora_rank        = 1024u;
        in_old.ff_local             = 640u;
        in_old.n_engram_layers      = 2u;
        in_old.engram_max_in        = 1280u;
        in_old.stage_holds_head     = true;
        in_old.tp_comm_preallocated = false;
        in_old.active_src_ratios    = {1u, 1u, 4u, 4u, 4u, 4u, 16u, 16u, 16u, 16u};

        Ds4Exl3HeadroomInputs in_new = in_old;
        in_new.prefill_chunk        = resolve_ds4_exl3_scratch_chunk(4096u, vram_16g, 4u);
        in_new.tp_comm_preallocated = true;

        const uint64_t avail_10g = 10ull << 30;
        const auto est_old = compute_ds4_exl3_ledger_headroom(in_old, avail_10g);
        const auto est_new = compute_ds4_exl3_ledger_headroom(in_new, avail_10g);
        const uint64_t saved_per_gpu =
            (est_old.total_headroom_bytes > est_new.total_headroom_bytes)
                ? (est_old.total_headroom_bytes - est_new.total_headroom_bytes)
                : 0ull;
        std::printf("INFO: 4x 16GiB chunk=4096 headroom/GPU: old=%.2f GiB -> new=%.2f GiB (saved=%.2f GiB/GPU, %.2f GiB across 4 GPUs)\n",
                    static_cast<double>(est_old.total_headroom_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(est_new.total_headroom_bytes) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(saved_per_gpu) / (1024.0 * 1024.0 * 1024.0),
                    static_cast<double>(saved_per_gpu * 4ull) / (1024.0 * 1024.0 * 1024.0));
        require(est_new.tp_comm_headroom_bytes == 0u && est_old.tp_comm_headroom_bytes > (300ull << 20),
                "4c: preallocated TP comm eliminates 336 MiB/GPU double-count");
        require(saved_per_gpu >= (2500ull << 20),
                "4c: tightened 4x chunk-4096 headroom reclaims >= 2.5 GiB/GPU (>= 10 GiB across 4 GPUs)");
        require(est_new.chunk_scratch_bytes >= (700ull << 20),
                "4c: tightened headroom still reserves full 1024-token scratch safety floor");
    }
}

#if defined(Q4_TEST_HAS_EMU)
// -----------------------------------------------------------------------------
// Tiny GGUF builders + CPU-EMU tests for 1A (DS4 TP=2 KV format) and 3B (Hy4 T>8)
// -----------------------------------------------------------------------------
struct TensorDef {
    std::string          name;
    std::vector<int64_t> ne;
    uint32_t             type = q4::T_F32;
    std::vector<uint8_t> bytes;
};

TensorDef make_tensor(const std::string &name, const std::vector<int64_t> &ne, uint32_t type = q4::T_F32) {
    TensorDef t;
    t.name = name;
    t.ne   = ne;
    t.type = type;
    int64_t n = 1;
    for (int64_t d : ne) n *= d;
    const uint64_t seed = fnv1a(name);
    const double s = (ne.size() == 1) ? 0.08 : (0.30 / std::sqrt(static_cast<double>(ne[0])));
    std::vector<float> vals(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        float v = static_cast<float>(s * unit_of(seed, static_cast<size_t>(i)));
        if (ne.size() == 1 && name.find("norm") != std::string::npos) {
            v = static_cast<float>(1.0 + 0.04 * unit_of(seed, static_cast<size_t>(i)));
        }
        vals[static_cast<size_t>(i)] = v;
    }
    const int64_t n_in  = ne[0];
    const int64_t nrows = n / n_in;
    const size_t rb     = q4::row_bytes(type, n_in);
    t.bytes.resize(static_cast<size_t>(nrows) * rb);
    for (int64_t r = 0; r < nrows; ++r) {
        q4::quantize_row(type, vals.data() + static_cast<size_t>(r * n_in),
                         t.bytes.data() + static_cast<size_t>(r) * rb, n_in);
    }
    return t;
}

class KvWriter {
public:
    std::vector<uint8_t> bytes;
    uint64_t count = 0;
    void put_u32(uint32_t v) { for (int b = 0; b < 4; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_u64(uint64_t v) { for (int b = 0; b < 8; ++b) bytes.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); }
    void put_f32(float v) { uint32_t bits; std::memcpy(&bits, &v, 4); put_u32(bits); }
    void put_str(const std::string &s) { put_u64(s.size()); bytes.insert(bytes.end(), s.begin(), s.end()); }
    void u32(const std::string &k, uint32_t v) { put_str(k); put_u32(4); put_u32(v); ++count; }
    void f32(const std::string &k, float v) { put_str(k); put_u32(6); put_f32(v); ++count; }
    void str(const std::string &k, const std::string &v) { put_str(k); put_u32(8); put_str(v); ++count; }
    void bool_val(const std::string &k, bool v) { put_str(k); put_u32(7); bytes.push_back(v ? 1 : 0); ++count; }
    void bool_array(const std::string &k, const std::vector<uint8_t> &vals) {
        put_str(k); put_u32(9); put_u32(7); put_u64(vals.size());
        for (uint8_t v : vals) bytes.push_back(v ? 1 : 0);
        ++count;
    }
    void u32_array(const std::string &k, const std::vector<uint32_t> &vals) {
        put_str(k); put_u32(9); put_u32(4); put_u64(vals.size());
        for (uint32_t v : vals) put_u32(v);
        ++count;
    }
    void i32_array(const std::string &k, const std::vector<int32_t> &vals) {
        put_str(k); put_u32(9); put_u32(5); put_u64(vals.size());
        for (int32_t v : vals) put_u32(static_cast<uint32_t>(v));
        ++count;
    }
    void u64_array(const std::string &k, const std::vector<uint64_t> &vals) {
        put_str(k); put_u32(9); put_u32(10); put_u64(vals.size());
        for (uint64_t v : vals) put_u64(v);
        ++count;
    }
    void f32_array(const std::string &k, const std::vector<float> &vals) {
        put_str(k); put_u32(9); put_u32(6); put_u64(vals.size());
        for (float v : vals) put_f32(v);
        ++count;
    }
};

void write_gguf(const std::string &path, KvWriter kv, const std::vector<TensorDef> &tensors) {
    constexpr uint64_t kAlign = 32;
    kv.u32("general.alignment", static_cast<uint32_t>(kAlign));
    std::vector<uint8_t> out;
    auto put_u32 = [&](uint32_t v) { for (int b = 0; b < 4; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    auto put_u64 = [&](uint64_t v) { for (int b = 0; b < 8; ++b) out.push_back(static_cast<uint8_t>((v >> (8 * b)) & 0xff)); };
    put_u32(0x46554747u); put_u32(3); put_u64(tensors.size()); put_u64(kv.count);
    out.insert(out.end(), kv.bytes.begin(), kv.bytes.end());
    uint64_t offset = 0;
    for (const TensorDef &t : tensors) {
        put_u64(t.name.size()); out.insert(out.end(), t.name.begin(), t.name.end());
        put_u32(static_cast<uint32_t>(t.ne.size()));
        for (int64_t d : t.ne) put_u64(static_cast<uint64_t>(d));
        put_u32(t.type); put_u64(offset);
        offset += (t.bytes.size() + kAlign - 1) / kAlign * kAlign;
    }
    while (out.size() % kAlign) out.push_back(0);
    for (const TensorDef &t : tensors) {
        out.insert(out.end(), t.bytes.begin(), t.bytes.end());
        while (out.size() % kAlign) out.push_back(0);
    }
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(reinterpret_cast<const char *>(out.data()), static_cast<std::streamsize>(out.size()));
}

void build_tiny_ds4_tp2_gguf(const std::string &path) {
    // Geometry satisfying MLA_FP4 ((HD - ROT) % 16 == 0 => 48 - 16 = 32) and TP=2 sharding (H=4, FF=64).
    const uint32_t NL = 2, E = 64, H = 4, KVR = 48, QR = 32, ROT = 16;
    const uint32_t IH = 4, ID = 16, NE = 4, NEU = 2, FF = 64, HC = 4, V = 64;
    KvWriter kv;
    kv.str("general.architecture", "deepseek41");
    kv.str("maya.meta_prefix", "deepseek41");
    kv.u32("deepseek41.block_count", NL);
    kv.u32("deepseek41.embedding_length", E);
    kv.u32("deepseek41.attention.head_count", H);
    kv.u32("deepseek41.attention.head_count_kv", 1);
    kv.u32("deepseek41.attention.key_length", KVR);
    kv.u32("deepseek41.attention.q_lora_rank", QR);
    kv.u32("deepseek41.attention.qk_head_dim", KVR);
    kv.u32("deepseek41.attention.output_lora_rank", 0);
    kv.u32("deepseek41.attention.output_group_count", 1);
    kv.u32("deepseek41.attention.sliding_window", 16);
    kv.u32("deepseek41.attention.indexer.head_count", IH);
    kv.u32("deepseek41.attention.indexer.key_length", ID);
    kv.u32("deepseek41.attention.indexer.top_k", 8);
    kv.u32("deepseek41.attention.indexer.candidate_block_size", 4);
    kv.u32("deepseek41.attention.indexer.candidate_source_layer", 0);
    kv.u32_array("deepseek41.attention.kv_source_layers", {0});
    kv.u32_array("deepseek41.attention.indexer.source_layers", {0});
    kv.u32("deepseek41.rope.dimension_count", ROT);
    kv.f32("deepseek41.rope.freq_base", 10000.0f);
    kv.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-6f);
    kv.u32("deepseek41.expert_count", NE);
    kv.u32("deepseek41.expert_used_count", NEU);
    kv.u32("deepseek41.expert_feed_forward_length", FF);
    kv.f32("deepseek41.expert_weights_scale", 1.5f);
    kv.u32("deepseek41.hyper_connection.count", HC);
    kv.u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    kv.u32("deepseek41.vocab_size", V);
    kv.bool_array("maya.layer_is_recurrent", std::vector<uint8_t>(NL, 0));
    kv.bool_array("maya.layer_is_side", std::vector<uint8_t>(NL, 0));

    std::vector<TensorDef> ts;
    const int64_t HC_OUT = static_cast<int64_t>(HC * HC + 2 * HC);
    ts.push_back(make_tensor("token_embd.weight", {E, V}));
    ts.push_back(make_tensor("output_norm.weight", {E}));
    ts.push_back(make_tensor("output.weight", {E, V}));
    for (uint32_t il = 0; il < NL; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        ts.push_back(make_tensor(p + "attn_norm.weight", {E}));
        ts.push_back(make_tensor(p + "ffn_norm.weight", {E}));
        ts.push_back(make_tensor(p + "hc_attn_fn.weight", {HC * E, HC_OUT}));
        ts.push_back(make_tensor(p + "hc_attn_base.weight", {HC_OUT}));
        ts.push_back(make_tensor(p + "hc_attn_scale.weight", {3}));
        ts.push_back(make_tensor(p + "hc_ffn_fn.weight", {HC * E, HC_OUT}));
        ts.push_back(make_tensor(p + "hc_ffn_base.weight", {HC_OUT}));
        ts.push_back(make_tensor(p + "hc_ffn_scale.weight", {3}));
        ts.push_back(make_tensor(p + "attn_q_a.weight", {E, QR}));
        ts.push_back(make_tensor(p + "attn_q_a_norm.weight", {QR}));
        ts.push_back(make_tensor(p + "attn_q_b.weight", {QR, H * KVR}));
        ts.push_back(make_tensor(p + "attn_kv.weight", {E, KVR}));
        ts.push_back(make_tensor(p + "attn_kv_a_norm.weight", {KVR}));
        ts.push_back(make_tensor(p + "attn_sinks.weight", {H}));
        ts.push_back(make_tensor(p + "attn_output.weight", {H * KVR, E}));
        if (il == 0) {
            ts.push_back(make_tensor(p + "attn_compressor_norm.weight", {KVR}));
            ts.push_back(make_tensor(p + "attn_compressor_gate.weight", {E, KVR}));
            ts.push_back(make_tensor(p + "attn_compressor_kv.weight", {E, KVR}));
            ts.push_back(make_tensor(p + "indexer.k_norm.weight", {ID}));
            ts.push_back(make_tensor(p + "indexer.proj.weight", {E, IH}));
            ts.push_back(make_tensor(p + "indexer.attn_k.weight", {KVR, ID}));
            ts.push_back(make_tensor(p + "indexer.attn_q_b.weight", {QR, IH * ID}));
        }
        ts.push_back(make_tensor(p + "ffn_gate_inp.weight", {E, NE}));
        ts.push_back(make_tensor(p + "exp_probs_b.bias", {NE}));
        ts.push_back(make_tensor(p + "exp_probs_b_vl.bias", {NE}));
        ts.push_back(make_tensor(p + "ffn_gate_exps.weight", {E, FF, NE}));
        ts.push_back(make_tensor(p + "ffn_up_exps.weight", {E, FF, NE}));
        ts.push_back(make_tensor(p + "ffn_down_exps.weight", {FF, E, NE}));
        ts.push_back(make_tensor(p + "ffn_gate_shexp.weight", {E, FF}));
        ts.push_back(make_tensor(p + "ffn_up_shexp.weight", {E, FF}));
        ts.push_back(make_tensor(p + "ffn_down_shexp.weight", {FF, E}));
    }
    write_gguf(path, std::move(kv), ts);
}

// Test 1A: agree_ds4_multistage_kv_format engages MLA_FP4 + idx_i8 from token 0 on TP=2 <= 24 GiB
// when planned_max_context >= 65536 (even when chunk 1 count=4 << 65536).
void test_ds4_tp2_planned_max_context_kv_agreement() {
    ScopedEnv e_devs("Q4_EMU_DEVICES", "2");
    ScopedEnv e_mem("Q4_EMU_MEM_MB", "16384");  // 16 GiB small-VRAM GPUs
    ScopedEnv e_wd("MAYA_Q4_WATCHDOG_S", "600");  // avoid false 30s timeout on slow CPU-EMU / TSan

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / ("maya_p6_hf3_ds4_kv_" + std::to_string(reinterpret_cast<uintptr_t>(&e_devs)));
    std::filesystem::create_directories(tmp_dir);
    const std::string gguf_path = (tmp_dir / "tiny_ds4.gguf").string();
    build_tiny_ds4_tp2_gguf(gguf_path);

    auto run_tp2_case = [&](uint32_t planned_ctx, bool repeatable, bool explicit_f16,
                            maya_kv_format &r0_fmt, maya_kv_format &r1_fmt,
                            bool &r0_ik, bool &r1_ik) {
        auto src = maya::loader::gguf_source::open(gguf_path);
        const auto reg = maya::loader::builtin_registry({});
        maya_file_view view{};
        view.struct_size  = sizeof(view);
        view.format       = "gguf";
        view.architecture = src->architecture().c_str();
        const auto mod = reg.select(view);
        auto mfiles = maya::loader::make_model_files(*src);
        auto inst   = maya::loader::create(mod, nullptr, &mfiles->files);
        auto geom   = maya::loader::read_geometry(*src);
        maya::loader::role_binder binder(*src, mfiles->files.n_layer);
        require(binder.bind(mod, inst.get(), geom) == 0, "1A: ds4 binder.bind succeeded");

        q4::gpu_backend_options gopt{};
        gopt.devices    = {0, 1};
        gopt.repeatable = repeatable;
        auto ops = q4::make_gpu_native_test_ops(gopt);

        auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, 2u, geom, *ops, 0, repeatable);
        auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, binder, 2u, geom, *ops, 1, repeatable);
        for (uint32_t r = 0; r < 2u; ++r) {
            maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
            mr->set_planned_max_context(planned_ctx);
            if (explicit_f16) mr->set_kv_format(MAYA_KV_F16);
            maya::e2e::gpu_model::tp_rank_config rcfg{};
            rcfg.tp_degree                = 2u;
            rcfg.tp_rank                  = r;
            rcfg.tp_devices               = {0, 1};
            rcfg.homogeneous              = true;
            rcfg.replicate_shared_experts = true;
            mr->configure_tp(rcfg);
            mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
        }

        maya::exec::MultiGpuAllReduce comm(*ops, {0, 1}, /*root_rank=*/0, repeatable, 4096u);
        maya::e2e::ds4_tp_stage_exec st{};
        st.ranks       = {m0.get(), m1.get()};
        st.devs        = {0, 1};
        st.layer_begin = 0u;
        st.layer_end   = 2u;
        st.holds_head  = true;
        st.comm        = &comm;

        const uint32_t chunk1[4] = {1u, 2u, 3u, 4u};  // 4 << 65536 (mirrors chunk 1 of 468K!)
#if defined(__SANITIZE_THREAD__)
        const uint32_t chunk1_n = 1u;
#else
        const uint32_t chunk1_n = 4u;
#endif
        std::vector<float> logits;
        maya::e2e::run_ds4_multigroup_tp_step(*ops, {st}, chunk1, chunk1_n, false, false, true, nullptr, &logits);
        r0_fmt = m0->kv_format();
        r1_fmt = m1->kv_format();
        r0_ik  = m0->indexer_quant();
        r1_ik  = m1->indexer_quant();
    };

    // Case 1: TP=2, planned_max_context=480000 on 16 GiB GPUs -> MUST engage MLA_FP4 + idx_i8 on BOTH ranks on chunk 1!
    {
        maya_kv_format f0 = MAYA_KV_F32, f1 = MAYA_KV_F32;
        bool ik0 = false, ik1 = false;
        run_tp2_case(480000u, /*repeatable=*/false, /*explicit_f16=*/false, f0, f1, ik0, ik1);
        require(f0 == MAYA_KV_MLA_FP4 && f1 == MAYA_KV_MLA_FP4 && ik0 && ik1,
                "1A: TP=2 planned_max_context=480000 on 16 GiB engages MLA_FP4 + idx_i8 identically on both ranks from token 0");
    }
    // Case 2: Negative control - planned_max_context=32768 (< 65536) stays uncompressed.
    {
        maya_kv_format f0 = MAYA_KV_F32, f1 = MAYA_KV_F32;
        bool ik0 = false, ik1 = false;
        run_tp2_case(32768u, /*repeatable=*/false, /*explicit_f16=*/false, f0, f1, ik0, ik1);
        require(f0 != MAYA_KV_MLA_FP4 && f0 == f1 && !ik0 && !ik1,
                "1A: TP=2 planned_max_context=32768 stays uncompressed identically on both ranks");
    }
    // Case 3: Negative control - repeatable mode never auto-promotes to lossy MLA_FP4.
    {
        maya_kv_format f0 = MAYA_KV_F32, f1 = MAYA_KV_F32;
        bool ik0 = false, ik1 = false;
        run_tp2_case(480000u, /*repeatable=*/true, /*explicit_f16=*/false, f0, f1, ik0, ik1);
        require(f0 != MAYA_KV_MLA_FP4 && f0 == f1 && !ik0 && !ik1,
                "1A: TP=2 repeatable mode does not auto-promote KV to MLA_FP4");
    }
    // Case 4: Negative control - explicit --kv f16 is preserved even at 480000.
    {
        maya_kv_format f0 = MAYA_KV_F32, f1 = MAYA_KV_F32;
        bool ik0 = false, ik1 = false;
        run_tp2_case(480000u, /*repeatable=*/false, /*explicit_f16=*/true, f0, f1, ik0, ik1);
        require(f0 == MAYA_KV_F16 && f1 == MAYA_KV_F16 && ik0 && ik1,
                "1A: TP=2 explicit --kv f16 preserved while auto idx_i8 still engages identically");
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
}

// Test 3B (CPU-EMU): Direct q4k_moevf_body masked -1 slot parity with Expert 0 resident and poisoned act!
void test_moevf_masked_slot_emu_parity() {
    ScopedEnv e_devs("Q4_EMU_DEVICES", "1");
    ScopedEnv e_mem("Q4_EMU_MEM_MB", "1024");

    q4::gpu_backend_options gopt{};
    gopt.devices    = {0};
    gopt.repeatable = false;
    auto ops = q4::make_gpu_native_test_ops(gopt);

    constexpr int32_t kNE = 4, kK = 4, kIn = 64, kOut = 64, kT = 16;
    const size_t rb  = q4::row_bytes(q4::T_Q4_0, kIn);
    const size_t est = static_cast<size_t>(kOut) * rb;

    std::vector<uint8_t> h_w(static_cast<size_t>(kNE) * est);
    for (int32_t e = 0; e < kNE; ++e) {
        for (int32_t r = 0; r < kOut; ++r) {
            std::vector<float> row(static_cast<size_t>(kIn));
            for (int32_t c = 0; c < kIn; ++c) {
                row[static_cast<size_t>(c)] = static_cast<float>(0.5 * unit_of(0x9000u + static_cast<uint64_t>(e * 997 + r), static_cast<size_t>(c)));
            }
            q4::quantize_row(q4::T_Q4_0, row.data(), h_w.data() + static_cast<size_t>(e) * est + static_cast<size_t>(r) * rb, kIn);
        }
    }

    // Build T=16 routing where slots j=1,3 are masked (-1, CPU RAM expert) and poisoned with huge stale d_act!
    std::vector<int32_t> h_sel(static_cast<size_t>(kT * kK));
    std::vector<float>   h_wts(static_cast<size_t>(kT * kK));
    std::vector<float>   h_act(static_cast<size_t>(kT * kK * kIn));
    for (int32_t t = 0; t < kT; ++t) {
        for (int32_t j = 0; j < kK; ++j) {
            const bool masked = ((t + j) & 1) != 0;
            h_sel[static_cast<size_t>(t * kK + j)] = masked ? -1 : ((t + j) % kNE);
            h_wts[static_cast<size_t>(t * kK + j)] = 0.25f * static_cast<float>(j + 1);
            for (int32_t c = 0; c < kIn; ++c) {
                h_act[static_cast<size_t>((t * kK + j) * kIn + c)] =
                    masked ? 1234.5f : static_cast<float>(0.4 * unit_of(0x3B00u + static_cast<uint64_t>(t * 17 + j), static_cast<size_t>(c)));
            }
        }
    }

    q4_launch l{};
    l.dev = 0;
    void *d_w    = ops->alloc(0, h_w.size(), q4_mem::device);
    void *d_act  = ops->alloc(0, h_act.size() * sizeof(float), q4_mem::device);
    void *d_sel  = ops->alloc(0, h_sel.size() * sizeof(int32_t), q4_mem::device);
    void *d_wts  = ops->alloc(0, h_wts.size() * sizeof(float), q4_mem::device);
    void *d_lane = ops->alloc(0, static_cast<size_t>(kT * kK * kOut) * sizeof(float), q4_mem::device);
    void *d_sh   = ops->alloc(0, static_cast<size_t>(kT * kOut) * sizeof(float), q4_mem::device);
    void *d_out1 = ops->alloc(0, static_cast<size_t>(kT * kOut) * sizeof(float), q4_mem::device);
    void *d_outb = ops->alloc(0, static_cast<size_t>(kT * kOut) * sizeof(float), q4_mem::device);

    ops->copy(l, d_w, h_w.data(), h_w.size());
    ops->copy(l, d_act, h_act.data(), h_act.size() * sizeof(float));
    ops->copy(l, d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t));
    ops->copy(l, d_wts, h_wts.data(), h_wts.size() * sizeof(float));
    ops->fill(l, d_lane, 0, static_cast<size_t>(kT * kK * kOut) * sizeof(float));
    ops->fill(l, d_sh, 0, static_cast<size_t>(kT * kOut) * sizeof(float));

    q4_wdesc wd{};
    wd.data          = static_cast<const uint8_t *>(d_w);
    wd.type          = q4::T_Q4_0;
    wd.n_in          = kIn;
    wd.n_out         = kOut;
    wd.row_bytes     = rb;
    wd.expert_stride = est;
    wd.scale         = 1.0f;

    q4_launch l_fast = l;
    l_fast.mode.fast          = 1;
    l_fast.mode.any_fast      = 1;
    l_fast.mode.verify_window = 1;
    l_fast.mode.fast_cls      = q4fast_experts;
    ops->reserve_fast(0, 4u << 20);

    // Run T=1 sequential for t=0..15.
    std::vector<float> y_seq(static_cast<size_t>(kT * kOut), 0.0f);
    for (int32_t t = 0; t < kT; ++t) {
        q4a_moe ma{};
        ma.gate = wd; ma.up = wd; ma.down = wd; ma.T = 1;
        ma.cur = static_cast<const float *>(d_sh); ma.ldx = kOut;
        ma.sel = static_cast<const int32_t *>(d_sel) + t * kK; ma.lsel = kK; ma.k0 = kK; ma.k_il = kK;
        ma.wts = static_cast<const float *>(d_wts) + t * kK; ma.lwt = kK;
        ma.act = static_cast<float *>(d_act) + t * kK * kIn; ma.lda = kIn;
        ma.lane = static_cast<float *>(d_lane); ma.ldlane = kOut;
        ma.sh = static_cast<const float *>(d_sh); ma.ldh = kOut;
        ma.out = static_cast<float *>(d_out1); ma.ldo = kOut;
        ma.n_ff = kIn; ma.n_embd = kOut; ma.n_expert = kNE;
        ops->moe_down(l_fast, ma);
        ops->copy(l, y_seq.data() + static_cast<size_t>(t * kOut), d_out1, static_cast<size_t>(kOut) * sizeof(float));
    }

    // Run T=16 batch (mirrors verify-window T=9..16) and also compare against non-fast canonical!
    q4a_moe mab{};
    mab.gate = wd; mab.up = wd; mab.down = wd; mab.T = kT;
    mab.cur = static_cast<const float *>(d_sh); mab.ldx = kOut;
    mab.sel = static_cast<const int32_t *>(d_sel); mab.lsel = kK; mab.k0 = kK; mab.k_il = kK;
    mab.wts = static_cast<const float *>(d_wts); mab.lwt = kK;
    mab.act = static_cast<float *>(d_act); mab.lda = kIn;
    mab.lane = static_cast<float *>(d_lane); mab.ldlane = kOut;
    mab.sh = static_cast<const float *>(d_sh); mab.ldh = kOut;
    mab.out = static_cast<float *>(d_outb); mab.ldo = kOut;
    mab.n_ff = kIn; mab.n_embd = kOut; mab.n_expert = kNE;
    ops->moe_down(l_fast, mab);
    std::vector<float> y_batch(static_cast<size_t>(kT * kOut), 0.0f);
    ops->copy(l, y_batch.data(), d_outb, y_batch.size() * sizeof(float));

    // Reference: canonical moe_down (fast=0) which already skipped e < 0 via q4m_expert_live!
    q4_launch l_canon = l;
    ops->moe_down(l_canon, mab);
    std::vector<float> y_canon(static_cast<size_t>(kT * kOut), 0.0f);
    ops->copy(l, y_canon.data(), d_outb, y_canon.size() * sizeof(float));
    ops->sync(l);

    const float diff_seq_batch = max_abs_diff(y_seq.data(), y_batch.data(), y_seq.size());
    const double cos_canon     = cosine_sim(y_canon.data(), y_batch.data(), y_canon.size());
    const float diff_canon     = max_abs_diff(y_canon.data(), y_batch.data(), y_canon.size());
    std::printf("INFO: 3B CPU-EMU moe_down masked -1 (T=1 vs T=16, poisoned act=1234.5): seq_vs_batch=%.6g, fast_vs_canon_max=%.6g, cos=%.6f\n",
                diff_seq_batch, diff_canon, cos_canon);
    require(diff_seq_batch == 0.0f,
            "3B: T=1 sequential vs T=16 batch moe_down with masked -1 slots is bit-exact");
    require(cos_canon > 0.999 && diff_canon < 0.5f,
            "3B: fast moe_down masked -1 slots never clamp to Expert 0 (matches canonical, zero poisoned leak)");

    ops->release(0, d_outb, q4_mem::device);
    ops->release(0, d_out1, q4_mem::device);
    ops->release(0, d_sh, q4_mem::device);
    ops->release(0, d_lane, q4_mem::device);
    ops->release(0, d_wts, q4_mem::device);
    ops->release(0, d_sel, q4_mem::device);
    ops->release(0, d_act, q4_mem::device);
    ops->release(0, d_w, q4_mem::device);
}

// -----------------------------------------------------------------------------
// Live DS4 EXL3 CPU-EMU tests for:
//   - P0: queued expert slot lifetime reservation (1-slot & 2-slot, exact A=1+256 / B=4+256
//         1024-tok counterexample, grouped & ungrouped, repeatable, and decode packing)
//   - P1: DS4 EXL3 scratch sub-chunking on solo forward_all and plain pipeline (1023..4096 rows)
//   - P2: DS4 TP whole-step preflight + late-failure boundary rollback (bad tail & late head failure)
// -----------------------------------------------------------------------------
class Exl3EmuDevOps final : public q4_dev_ops {
public:
    explicit Exl3EmuDevOps(std::unique_ptr<q4_dev_ops> inner) : inner_(std::move(inner)) {}

    const maya_backend_ops_v1 *table() const override { return inner_->table(); }
    std::string fast_entries(int dev) const override { return inner_->fast_entries(dev); }
    void fb(const q4_launch &l, const q4a_fb &a) override { inner_->fb(l, a); }
    void reserve_fast(int dev, uint64_t b) override { inner_->reserve_fast(dev, b); }
    void reserve_fitq(int dev, uint64_t b) override { inner_->reserve_fitq(dev, b); }
    void reserve_tc(int dev, const q4_tc_budget &b) override { inner_->reserve_tc(dev, b); }
    void set_bp4_head(int d, const uint8_t *p, int32_t n, float s, void *u) override { inner_->set_bp4_head(d, p, n, s, u); }
    uint64_t kernels2_launches() const override { return inner_->kernels2_launches(); }
    void mm_multi(const q4_launch &l, const q4a_mm *a, int n) override { inner_->mm_multi(l, a, n); }
    void hc_combine_norm(const q4_launch &l, const q4a_hc_combine &c, const q4a_norm &n) override { inner_->hc_combine_norm(l, c, n); }
    bool shexp_gu_swiglu(const q4_launch &l, const q4a_mm &g, const q4a_mm &u, float *o) override { return inner_->shexp_gu_swiglu(l, g, u, o); }
    bool shexp_down_swiglu(const q4_launch &l, const q4a_mm &d, const float *s, int32_t n) override { return inner_->shexp_down_swiglu(l, d, s, n); }
    bool shexp_pf_fused(const q4_launch &l, const q4a_mm &g, const q4a_mm &u, const q4a_mm &d) override { return inner_->shexp_pf_fused(l, g, u, d); }
    bool embed_raw_supported(uint32_t t) const override { return inner_->embed_raw_supported(t); }
    bool embed_raw(const q4_launch &l, const uint8_t *w, uint32_t t, uint64_t rb, int32_t a, int32_t b, int32_t c, float *o) override {
        return inner_->embed_raw(l, w, t, rb, a, b, c, o);
    }
    void norm_rope_ext(const q4_launch &l, const maya_norm_rope_desc &a) override { inner_->norm_rope_ext(l, a); }
    void epilogue_ext(const q4_launch &l, const maya_epilogue_desc &a) override { inner_->epilogue_ext(l, a); }
    void kda_ext(const q4_launch &l, const maya_kda_desc &a) override { inner_->kda_ext(l, a); }
    void mla_ext(const q4_launch &l, const maya_mla_desc &a) override { inner_->mla_ext(l, a); }
    void msa_ext(const q4_launch &l, const maya_msa_desc &a) override { inner_->msa_ext(l, a); }
    void swa_ext(const q4_launch &l, const maya_swa_desc &a) override { inner_->swa_ext(l, a); }
    void hc_stream_ext(const q4_launch &l, const maya_hc_stream_desc &a) override { inner_->hc_stream_ext(l, a); }
    void kv_step_ext(const q4_launch &l, const maya_kv_step_desc &a) override { inner_->kv_step_ext(l, a); }
    void ik2_ext(const q4_launch &l, const q4a_ik2 &a) override { inner_->ik2_ext(l, a); }
    void nc_ext(const q4_launch &l, const q4a_nc &a) override { inner_->nc_ext(l, a); }
    void glm53_ext(const q4_launch &l, const q4a_glm53 &a) override { inner_->glm53_ext(l, a); }
    void hy4_ext(const q4_launch &l, const q4a_hy4 &a) override { inner_->hy4_ext(l, a); }

    bool tp_comm_create(const int32_t *devs, size_t n_devs, size_t max_floats, uint8_t mode, bool high_prio,
                        int32_t *comm_id_out, uint8_t *effective_mode_out, bool *full_p2p_out) override {
        return inner_->tp_comm_create(devs, n_devs, max_floats, mode, high_prio, comm_id_out, effective_mode_out, full_p2p_out);
    }
    void tp_comm_destroy(int32_t comm_id) override { inner_->tp_comm_destroy(comm_id); }
    void tp_comm_all_reduce(int32_t comm_id, const float *const *rank_in, float *const *rank_out, size_t n_floats,
                            const float *const *rank_residual, bool sync_after) override {
        inner_->tp_comm_all_reduce(comm_id, rank_in, rank_out, n_floats, rank_residual, sync_after);
    }
    bool tp_comm_all_reduce_fp32(int32_t comm_id, const float *const *rank_in, float *const *rank_out, size_t n_floats,
                                 const float *const *rank_residual, bool sync_after) override {
        return inner_->tp_comm_all_reduce_fp32(comm_id, rank_in, rank_out, n_floats, rank_residual, sync_after);
    }
    void tp_comm_sync(int32_t comm_id) override { inner_->tp_comm_sync(comm_id); }
    bool tp_comm_get_meta(int32_t comm_id, q4_tp_comm_meta *out) const override {
        return inner_->tp_comm_get_meta(comm_id, out);
    }
    bool tp_comm_get_last_call(int32_t comm_id, q4_tp_comm_last_call *out) const override {
        return inner_->tp_comm_get_last_call(comm_id, out);
    }

    int n_devices() const override { return inner_->n_devices(); }
    q4_dev_info info(int dev) const override { return inner_->info(dev); }
    void *alloc(int dev, size_t bytes, q4_mem kind) override {
        maybe_inject_failure(dev, /*kind_tag=*/1, kind);
        return inner_->alloc(dev, bytes, kind);
    }
    void release(int dev, void *p, q4_mem kind) override { inner_->release(dev, p, kind); }
    void *mapped_host_base(void *m) const override { return inner_->mapped_host_base(m); }
    void *device_ptr(void *m) const override { return inner_->device_ptr(m); }
    void copy(const q4_launch &l, void *dst, const void *src, size_t n) override {
        if (l.queue == q4_queue_copy) {
            copy_queue_calls_.fetch_add(1u, std::memory_order_relaxed);
            if (tp_layer_copy_window_.load(std::memory_order_acquire)) {
                copy_queue_in_layer_window_.fetch_add(1u, std::memory_order_relaxed);
            }
        }
        inner_->copy(l, dst, src, n);
    }
    void copy_peer(int dd, void *dst, int sd, const void *src, size_t n) override { inner_->copy_peer(dd, dst, sd, src, n); }
    void fill(const q4_launch &l, void *dst, int byte, size_t n) override { inner_->fill(l, dst, byte, n); }
    int event_record(const q4_launch &l) override { return inner_->event_record(l); }
    void event_wait(const q4_launch &l, int ev) override { inner_->event_wait(l, ev); }
    bool event_done(int ev) override { return inner_->event_done(ev); }
    void event_free(int ev) override { inner_->event_free(ev); }
    void sync(const q4_launch &l) override { inner_->sync(l); }
    void graph_begin(const q4_launch &l) override { inner_->graph_begin(l); }
    int graph_end(const q4_launch &l) override { return inner_->graph_end(l); }
    void graph_launch(const q4_launch &l, int g) override { inner_->graph_launch(l, g); }
    void graph_free(int g) override { inner_->graph_free(g); }
    void mm(const q4_launch &l, const q4a_mm &a) override { inner_->mm(l, a); }
    void quant_q8(const q4_launch &l, const q4a_mm &a) override { inner_->quant_q8(l, a); }
    void norm(const q4_launch &l, const q4a_norm &a) override { inner_->norm(l, a); }
    void rope(const q4_launch &l, const q4a_rope &a) override { inner_->rope(l, a); }
    void elem(const q4_launch &l, const q4a_elem &a) override {
        maybe_inject_failure(l.dev, /*kind_tag=*/2, q4_mem::device);
        inner_->elem(l, a);
    }
    void steer(const q4_launch &l, const q4a_steer &a) override { inner_->steer(l, a); }
    void hc_up_mix(const q4_launch &l, const q4a_hc &a) override { inner_->hc_up_mix(l, a); }
    void hc_combine(const q4_launch &l, const q4a_hc &a) override { inner_->hc_combine(l, a); }
    void router(const q4_launch &l, const q4a_router &a) override { inner_->router(l, a); }
    void moe_count(const q4_launch &l, const q4a_moe &a) override { inner_->moe_count(l, a); }
    void moe_scan(const q4_launch &l, const q4a_moe &a) override { inner_->moe_scan(l, a); }
    void moe_fill(const q4_launch &l, const q4a_moe &a) override { inner_->moe_fill(l, a); }
    void moe_up(const q4_launch &l, const q4a_moe &a) override { inner_->moe_up(l, a); }
    void moe_down(const q4_launch &l, const q4a_moe &a) override { inner_->moe_down(l, a); }
    void attn_prep(const q4_launch &l, const q4a_attn_prep &a) override { inner_->attn_prep(l, a); }
    void qsa_pool(const q4_launch &l, const q4a_qsa &a) override { inner_->qsa_pool(l, a); }
    void qsa_score(const q4_launch &l, const q4a_qsa &a) override { inner_->qsa_score(l, a); }
    void qsa_topk(const q4_launch &l, const q4a_qsa &a) override { inner_->qsa_topk(l, a); }
    void attn(const q4_launch &l, const q4a_attn &a) override { inner_->attn(l, a); }
    void attn_merge(const q4_launch &l, const q4a_attn &a) override { inner_->attn_merge(l, a); }
    void gdn_conv(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_conv(l, a); }
    void gdn_prep(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_prep(l, a); }
    void gdn_scan(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_scan(l, a); }
    void gdn_wy(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_wy(l, a); }
    void gdn_out(const q4_launch &l, const q4a_gdn &a) override { inner_->gdn_out(l, a); }
    void ple_gate(const q4_launch &l, const q4a_ple &a) override { inner_->ple_gate(l, a); }
    void ple_conv(const q4_launch &l, const q4a_ple &a) override { inner_->ple_conv(l, a); }
    void embed(const q4_launch &l, const q4a_head &a) override { inner_->embed(l, a); }
    void mtp_in(const q4_launch &l, const q4a_head &a) override { inner_->mtp_in(l, a); }
    void draft_pick(const q4_launch &l, const q4a_head &a) override { inner_->draft_pick(l, a); }
    void decode_rows(const q4_launch &l, const q4a_mm &a) override { inner_->decode_rows(l, a); }
    void selftest(const q4_launch &l, const q4a_selftest &a) override { inner_->selftest(l, a); }

    bool argmax_rows(const q4_launch &l, const float *logits, int32_t n_rows, int32_t n_vocab,
                     void *scratch, int32_t *out_dev) override {
        if (inner_->argmax_rows(l, logits, n_rows, n_vocab, scratch, out_dev)) return true;
        if (!logits || !out_dev || n_rows <= 0 || n_vocab <= 0) return false;
        for (int32_t r = 0; r < n_rows; ++r) {
            const float *row = logits + static_cast<size_t>(r) * static_cast<size_t>(n_vocab);
            int32_t best     = 0;
            float   mx       = row[0];
            bool    bad      = !std::isfinite(mx);
            for (int32_t v = 1; v < n_vocab && !bad; ++v) {
                if (!std::isfinite(row[v])) { bad = true; break; }
                if (row[v] > mx) { mx = row[v]; best = v; }
            }
            out_dev[r] = bad ? -1 : best;
        }
        return true;
    }

    void ds4_ext(const q4_launch &l, const q4a_ds4 &a) override {
        if (tp_layer_copy_watch_expected_.load(std::memory_order_acquire) > 0u) {
            if (a.op == q4_ds4_hc_init) {
                tp_layer_hc_posts_.store(0u, std::memory_order_relaxed);
                tp_layer_copy_window_.store(true, std::memory_order_release);
            } else if (a.op == q4_ds4_hc_post) {
                const uint64_t seen = tp_layer_hc_posts_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
                if (seen >= tp_layer_copy_watch_expected_.load(std::memory_order_acquire)) {
                    tp_layer_copy_window_.store(false, std::memory_order_release);
                }
            }
        }
        if (ds4_op_fail_armed_.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(inj_mtx_);
            if (ds4_op_fail_armed_.load(std::memory_order_relaxed) &&
                l.dev == ds4_op_fail_dev_ && a.op == static_cast<int32_t>(ds4_op_fail_op_)) {
                ds4_op_fail_fired_ = true;
                ds4_op_fail_armed_.store(false, std::memory_order_release);
                throw std::runtime_error("injected ds4_ext op failure on dev " + std::to_string(l.dev));
            }
        }
        maybe_inject_failure(l.dev, /*kind_tag=*/0, q4_mem::device);
        if (a.op == q4_ds4_exl3_trellis_had128) {
            const uint32_t T   = static_cast<uint32_t>(a.T);
            const uint32_t dim = static_cast<uint32_t>(a.E);
            if (a.mode == 0) {
                maya::exl3::trellis_pre_had128(a.x, static_cast<uint32_t>(a.exl3_ldx), a.exl3_scales, a.out, dim, T);
            } else if (a.mode == 1) {
                std::vector<float> tmp(static_cast<size_t>(T) * dim);
                std::memcpy(tmp.data(), a.x, tmp.size() * sizeof(float));
                std::vector<float> wts;
                if (a.route_scale != 1.0f) wts.assign(T, a.route_scale);
                maya::exl3::trellis_post_had128(tmp.data(), a.exl3_scales, a.out, static_cast<uint32_t>(a.exl3_ldy),
                                                dim, T, false, wts.empty() ? nullptr : wts.data());
            } else {
                std::vector<float> tmp(static_cast<size_t>(T) * dim);
                std::memcpy(tmp.data(), a.x, tmp.size() * sizeof(float));
                std::vector<float> wts(T, a.route_scale);
                maya::exl3::trellis_post_had128(tmp.data(), a.exl3_scales, a.out, static_cast<uint32_t>(a.exl3_ldy),
                                                dim, T, true, wts.data());
            }
            return;
        }
        if (a.op == q4_ds4_exl3_trellis_mm) {
            const uint32_t T  = static_cast<uint32_t>(a.T);
            const uint32_t K  = static_cast<uint32_t>(a.D);
            const uint32_t N  = static_cast<uint32_t>(a.E);
            const uint32_t k2 = static_cast<uint32_t>(a.kv_fmt);
            const uint8_t  cb = static_cast<uint8_t>(a.mode);
            maya::exl3::trellis_mm_nslice(a.raw_u8, K, N, k2, cb, a.x, a.out, T, 0u, N / 16u, N);
            return;
        }
        if (a.op == q4_ds4_exl3_trellis_moe_t1) {
            const auto &mb = *static_cast<const maya::exl3::Exl3MoeT1Batch *>(a.exl3_moe_batch);
            auto swiglu_clamp = [](float g, float u, float lim) -> float {
                if (lim > 0.0f) {
                    if (g > lim) g = lim;
                    if (u > lim) u = lim;
                    if (u < -lim) u = -lim;
                }
                const float sg = g / (1.0f + std::exp(-g));
                return sg * u;
            };
            if (mb.grouped_prefill != nullptr) {
                const auto &gp = *mb.grouped_prefill;
                if (!gp.add_to_out) {
                    std::memset(gp.d_y_out, 0, static_cast<size_t>(gp.T) * gp.E * sizeof(float));
                }
                for (uint32_t ei = 0u; ei < gp.n_exp; ++ei) {
                    const auto &ex = gp.h_experts[ei];
                    const uint32_t M = ex.row_count;
                    if (M == 0u) continue;
                    std::vector<float> gx(static_cast<size_t>(M) * gp.E);
                    for (uint32_t r = 0u; r < M; ++r) {
                        const int32_t tok = gp.h_tok_idx[ex.row_begin + r];
                        std::memcpy(gx.data() + static_cast<size_t>(r) * gp.E,
                                    gp.d_x + static_cast<size_t>(tok) * gp.E,
                                    static_cast<size_t>(gp.E) * sizeof(float));
                    }
                    std::vector<float> g1(static_cast<size_t>(M) * gp.FF, 0.0f);
                    std::vector<float> g3(static_cast<size_t>(M) * gp.FF, 0.0f);
                    std::vector<float> hh(static_cast<size_t>(M) * gp.FF, 0.0f);
                    std::vector<float> y2(static_cast<size_t>(M) * gp.E, 0.0f);
                    maya::exl3::trellis_gemm_f32(ex.w1_trellis, ex.w1_suh, ex.w1_svh, gp.E, gp.FF, ex.k2_1, ex.cb_1,
                                                 gx.data(), gp.E, g1.data(), gp.FF, M);
                    maya::exl3::trellis_gemm_f32(ex.w3_trellis, ex.w3_suh, ex.w3_svh, gp.E, gp.FF, ex.k2_3, ex.cb_3,
                                                 gx.data(), gp.E, g3.data(), gp.FF, M);
                    for (size_t i = 0; i < hh.size(); ++i) hh[i] = swiglu_clamp(g1[i], g3[i], gp.swiglu_lim);
                    maya::exl3::trellis_gemm_f32(ex.w2_trellis, ex.w2_suh, ex.w2_svh, gp.FF, gp.E, ex.k2_2, ex.cb_2,
                                                 hh.data(), gp.FF, y2.data(), gp.E, M);
                    for (uint32_t r = 0u; r < M; ++r) {
                        const int32_t tok = gp.h_tok_idx[ex.row_begin + r];
                        const float   wt  = gp.d_tok_wt[ex.row_begin + r];
                        float *dst = gp.d_y_out + static_cast<size_t>(tok) * gp.E;
                        const float *src = y2.data() + static_cast<size_t>(r) * gp.E;
                        for (uint32_t c = 0u; c < gp.E; ++c) dst[c] += wt * src[c];
                    }
                }
                return;
            }
            if (!mb.add_to_out) {
                std::memset(mb.d_y_out, 0, static_cast<size_t>(mb.E) * sizeof(float));
            }
            std::vector<float> g1(mb.FF), g3(mb.FF), hh(mb.FF), y2(mb.E);
            for (uint32_t bi = 0u; bi < mb.n_exp; ++bi) {
                const auto &sl = mb.slots[bi];
                maya::exl3::trellis_gemm_f32(sl.w1_trellis, sl.w1_suh, sl.w1_svh, mb.E, mb.FF, sl.k2_1, sl.cb_1,
                                             mb.d_x, mb.E, g1.data(), mb.FF, 1u);
                maya::exl3::trellis_gemm_f32(sl.w3_trellis, sl.w3_suh, sl.w3_svh, mb.E, mb.FF, sl.k2_3, sl.cb_3,
                                             mb.d_x, mb.E, g3.data(), mb.FF, 1u);
                for (uint32_t i = 0u; i < mb.FF; ++i) hh[i] = swiglu_clamp(g1[i], g3[i], mb.swiglu_lim);
                maya::exl3::trellis_gemm_f32(sl.w2_trellis, sl.w2_suh, sl.w2_svh, mb.FF, mb.E, sl.k2_2, sl.cb_2,
                                             hh.data(), mb.FF, y2.data(), mb.E, 1u);
                for (uint32_t c = 0u; c < mb.E; ++c) mb.d_y_out[c] += sl.weight * y2[c];
            }
            return;
        }
        inner_->ds4_ext(l, a);
    }

    void arm_fail_alloc_when_busy(const maya::e2e::gpu_model *gm, int dev = 0, uint32_t min_pos = 0u) {
        std::lock_guard<std::mutex> lk(inj_mtx_);
        watch_gm_          = gm;
        watch_dev_         = dev;
        min_watch_pos_     = min_pos;
        fail_kind_tag_     = 1;
        injected_fired_    = false;
        observed_busy_     = false;
        completed_at_fail_ = 0u;
        inj_armed_.store(true, std::memory_order_release);
    }

    void arm_fail_ds4_op_when_busy(const maya::e2e::gpu_model *gm, int dev = 0, uint32_t min_pos = 0u) {
        std::lock_guard<std::mutex> lk(inj_mtx_);
        watch_gm_          = gm;
        watch_dev_         = dev;
        min_watch_pos_     = min_pos;
        fail_kind_tag_     = 0;
        injected_fired_    = false;
        observed_busy_     = false;
        completed_at_fail_ = 0u;
        inj_armed_.store(true, std::memory_order_release);
    }

    void arm_fail_elem_when_busy(const maya::e2e::gpu_model *gm, int dev = 0, uint32_t min_pos = 0u) {
        std::lock_guard<std::mutex> lk(inj_mtx_);
        watch_gm_          = gm;
        watch_dev_         = dev;
        min_watch_pos_     = min_pos;
        fail_kind_tag_     = 2;
        injected_fired_    = false;
        observed_busy_     = false;
        completed_at_fail_ = 0u;
        inj_armed_.store(true, std::memory_order_release);
    }

    void arm_fail_ds4_op(int dev, q4_ds4_op op) {
        std::lock_guard<std::mutex> lk(inj_mtx_);
        ds4_op_fail_dev_   = dev;
        ds4_op_fail_op_    = op;
        ds4_op_fail_fired_ = false;
        ds4_op_fail_armed_.store(true, std::memory_order_release);
    }

    void disarm_ds4_op_fail() {
        ds4_op_fail_armed_.store(false, std::memory_order_release);
    }

    bool ds4_op_fail_fired() const {
        std::lock_guard<std::mutex> lk(inj_mtx_);
        return ds4_op_fail_fired_;
    }

    void reset_copy_queue_stats() {
        copy_queue_calls_.store(0u, std::memory_order_release);
        copy_queue_in_layer_window_.store(0u, std::memory_order_release);
        tp_layer_hc_posts_.store(0u, std::memory_order_release);
        tp_layer_copy_window_.store(false, std::memory_order_release);
    }

    void arm_tp_layer_copy_watch(uint64_t expected_hc_posts) {
        reset_copy_queue_stats();
        tp_layer_copy_watch_expected_.store(expected_hc_posts, std::memory_order_release);
    }

    void disarm_tp_layer_copy_watch() {
        tp_layer_copy_watch_expected_.store(0u, std::memory_order_release);
        tp_layer_copy_window_.store(false, std::memory_order_release);
    }

    uint64_t copy_queue_calls() const noexcept {
        return copy_queue_calls_.load(std::memory_order_acquire);
    }

    uint64_t copy_queue_in_layer_window() const noexcept {
        return copy_queue_in_layer_window_.load(std::memory_order_acquire);
    }

    void disarm_injection() {
        inj_armed_.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(inj_mtx_);
        watch_gm_      = nullptr;
        fail_kind_tag_ = -1;
    }

    bool injected_fired() const {
        std::lock_guard<std::mutex> lk(inj_mtx_);
        return injected_fired_;
    }

    bool observed_busy_at_throw() const {
        std::lock_guard<std::mutex> lk(inj_mtx_);
        return observed_busy_;
    }

    uint64_t completed_at_throw() const {
        std::lock_guard<std::mutex> lk(inj_mtx_);
        return completed_at_fail_;
    }

private:
    void maybe_inject_failure(int dev, int kind_tag, q4_mem kind) {
        if (!inj_armed_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(inj_mtx_);
        if (!watch_gm_ || dev != watch_dev_ || kind_tag != fail_kind_tag_) return;
        if (kind_tag == 1 && kind != q4_mem::device) return;
        if (watch_gm_->position() < min_watch_pos_) return;
        if (watch_gm_->ds4_cpu_async_idle()) return;
        observed_busy_     = true;
        completed_at_fail_ = watch_gm_->ds4_cpu_async_completed_jobs();
        injected_fired_    = true;
        fail_kind_tag_     = -1;
        inj_armed_.store(false, std::memory_order_release);
        throw std::runtime_error(kind_tag == 1 ? "injected post-submit scratch alloc failure"
                                               : (kind_tag == 2 ? "injected post-submit elem GPU failure"
                                                                : "injected post-submit ds4_ext GPU failure"));
    }

    std::unique_ptr<q4_dev_ops> inner_;
    std::atomic<bool>           inj_armed_{false};
    mutable std::mutex          inj_mtx_;
    const maya::e2e::gpu_model *watch_gm_          = nullptr;
    int                         watch_dev_         = 0;
    uint32_t                    min_watch_pos_     = 0u;
    int                         fail_kind_tag_     = -1;
    bool                        injected_fired_    = false;
    bool                        observed_busy_     = false;
    uint64_t                    completed_at_fail_ = 0u;
    std::atomic<bool>           ds4_op_fail_armed_{false};
    int                         ds4_op_fail_dev_   = -1;
    q4_ds4_op                   ds4_op_fail_op_    = q4_ds4_moe_route;
    bool                        ds4_op_fail_fired_ = false;
    std::atomic<uint64_t>       copy_queue_calls_{0u};
    std::atomic<uint64_t>       copy_queue_in_layer_window_{0u};
    std::atomic<uint64_t>       tp_layer_copy_watch_expected_{0u};
    std::atomic<uint64_t>       tp_layer_hc_posts_{0u};
    std::atomic<bool>           tp_layer_copy_window_{false};
};

uint16_t exl3_f32_to_f16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    const uint32_t s = (u >> 16) & 0x8000u;
    const uint32_t a = u & 0x7fffffffu;
    if (a > 0x7f800000u) return static_cast<uint16_t>(s | 0x7e00u);
    if (a >= 0x477ff000u) return static_cast<uint16_t>(s | 0x7c00u);
    if (a < 0x38800000u) {
        float af = 0.0f;
        std::memcpy(&af, &a, 4u);
        const uint32_t q = static_cast<uint32_t>(std::nearbyint(af * 16777216.0f));
        return static_cast<uint16_t>(s | q);
    }
    const uint32_t r = a + 0xfffu + ((a >> 13) & 1u) - (112u << 23);
    return static_cast<uint16_t>(s | (r >> 13));
}

uint16_t exl3_f32_to_bf16(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4u);
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

struct Exl3ShardBuilder {
    struct Entry {
        std::string          name;
        std::string          dtype;
        std::vector<int64_t> shape;
        uint64_t             off = 0u;
        uint64_t             len = 0u;
    };
    std::vector<Entry>   entries;
    std::vector<uint8_t> data;
    void add(const std::string &name, const std::string &dtype, const std::vector<int64_t> &shape,
             const void *src, size_t nbytes) {
        while ((data.size() & 7u) != 0u) data.push_back(0u);
        Entry e{name, dtype, shape, static_cast<uint64_t>(data.size()), static_cast<uint64_t>(nbytes)};
        entries.push_back(std::move(e));
        const auto *b = static_cast<const uint8_t *>(src);
        data.insert(data.end(), b, b + nbytes);
    }
    void write(const std::filesystem::path &path) const {
        std::string hdr = "{";
        for (size_t i = 0u; i < entries.size(); ++i) {
            const auto &e = entries[i];
            if (i > 0u) hdr += ",";
            hdr += "\"" + e.name + "\":{\"dtype\":\"" + e.dtype + "\",\"shape\":[";
            for (size_t d = 0u; d < e.shape.size(); ++d) {
                if (d > 0u) hdr += ",";
                hdr += std::to_string(e.shape[d]);
            }
            hdr += "],\"data_offsets\":[" + std::to_string(e.off) + "," + std::to_string(e.off + e.len) + "]}";
        }
        hdr += "}";
        while (((8u + hdr.size()) & 7u) != 0u) hdr.push_back(' ');
        const uint64_t hlen = static_cast<uint64_t>(hdr.size());
        std::ofstream os(path, std::ios::binary | std::ios::trunc);
        os.write(reinterpret_cast<const char *>(&hlen), 8);
        os.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        if (!data.empty()) os.write(reinterpret_cast<const char *>(data.data()), static_cast<std::streamsize>(data.size()));
    }
};

// Builds a compact, deterministic DS4 EXL3 safetensors directory with NE=8 experts and deterministic
// router steering on layer 0 so tok 0 -> {0,1} (A,B), tok 1 -> {1,2} (B,C), tok 2 -> {2,3},
// tok 3 -> {4,5}, tok 4 -> {6,7}.
void build_tiny_ds4_exl3_dir(const std::filesystem::path &dir, uint32_t nl = 2u, uint32_t ne = 8u,
                             uint32_t ff = 128u, const std::vector<uint32_t> *layer_k2 = nullptr) {
    std::filesystem::create_directories(dir);
    uint32_t rng_s = 0x40d6cafeu;
    auto rng_u32 = [&]() -> uint32_t {
        uint32_t x = rng_s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        rng_s = x;
        return x;
    };
    auto rng_u = [&](float lo, float hi) -> float {
        return lo + (hi - lo) * (static_cast<float>(rng_u32() & 0x00ffffffu) / static_cast<float>(0x01000000u));
    };

    const uint32_t E = 128u, V = 128u, H = 2u, HD = 128u, QR = 128u;
    const uint32_t OG = 2u, OL = 128u, OA_PER = (H / OG) * HD, OA_TOT = OG * OL;
    const uint32_t IH = 2u, ID = 128u, FF = ff, HC = 4u;

    {
        std::ofstream cf(dir / "config.json", std::ios::trunc);
        cf << "{\n"
              "  \"architectures\": [\"DeepseekV41ForCausalLM\"],\n"
              "  \"model_type\": \"deepseek_v41\",\n"
              "  \"quantization_config\": {\"quant_method\": \"exl3\", \"codebook\": \"mul1\", \"head_bits\": 6, \"avg_bits\": 3.5},\n"
              "  \"text_config\": {\n"
              "    \"model_type\": \"deepseek_v41_text\",\n"
              "    \"vocab_size\": " << V << ",\n"
              "    \"hidden_size\": " << E << ",\n"
              "    \"moe_intermediate_size\": " << FF << ",\n"
              "    \"num_hidden_layers\": " << nl << ",\n"
              "    \"num_attention_heads\": " << H << ",\n"
              "    \"num_key_value_heads\": 1,\n"
              "    \"head_dim\": " << HD << ",\n"
              "    \"qk_rope_head_dim\": 64,\n"
              "    \"q_lora_rank\": " << QR << ",\n"
              "    \"o_lora_rank\": " << OL << ",\n"
              "    \"o_groups\": " << OG << ",\n"
              "    \"swiglu_limit\": 10.0,\n"
              "    \"rms_norm_eps\": 1e-6,\n"
              "    \"rope_theta\": 10000,\n"
              "    \"compress_rope_theta\": 160000,\n"
              "    \"n_routed_experts\": " << ne << ",\n"
              "    \"num_experts_per_tok\": 2,\n"
              "    \"routed_scaling_factor\": 1.5,\n"
              "    \"sliding_window\": 4,\n"
              "    \"compress_ratios\": [0, 0],\n"
              "    \"kv_source_layer_ids\": [],\n"
              "    \"index_source_layer_ids\": [],\n"
              "    \"index_n_heads\": " << IH << ",\n"
              "    \"index_head_dim\": " << ID << ",\n"
              "    \"index_topk\": 8,\n"
              "    \"candidate_block_size\": 4,\n"
              "    \"candidate_source_layer_id\": 1,\n"
              "    \"candidate_top_k_blocks\": 4,\n"
              "    \"hc_mult\": " << HC << ",\n"
              "    \"hc_sinkhorn_iters\": 6,\n"
              "    \"hc_eps\": 1e-6,\n"
              "    \"mhc_n_streams\": " << HC << ",\n"
              "    \"mhc_sinkhorn_iters\": 6,\n"
              "    \"mhc_eps\": 1e-6,\n"
              "    \"max_position_embeddings\": 8192\n"
              "  }\n"
              "}\n";
    }

    Exl3ShardBuilder shard;
    std::vector<std::pair<std::string, std::string>> wmap;
    const std::string sname = "model-00001-of-00001.safetensors";

    auto add_bf16 = [&](const std::string &name, const std::vector<int64_t> &shape, float scale, float bias = 0.0f) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = exl3_f32_to_bf16(bias + rng_u(-scale, scale));
        shard.add(name, "BF16", shape, v.data(), v.size() * sizeof(uint16_t));
        wmap.emplace_back(name, sname);
    };
    auto add_f16 = [&](const std::string &name, const std::vector<int64_t> &shape, float scale) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = exl3_f32_to_f16(rng_u(-scale, scale));
        shard.add(name, "F16", shape, v.data(), v.size() * sizeof(uint16_t));
        wmap.emplace_back(name, sname);
    };
    auto add_f32 = [&](const std::string &name, const std::vector<int64_t> &shape, float scale, float bias = 0.0f) {
        size_t n = 1u;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = bias + rng_u(-scale, scale);
        shard.add(name, "F32", shape, v.data(), v.size() * sizeof(float));
        wmap.emplace_back(name, sname);
    };
    auto add_exl3 = [&](const std::string &base, uint32_t k, uint32_t n, uint32_t k2, float sc_u = 0.15f, float sc_v = 0.12f) {
        const size_t n_i16 = static_cast<size_t>(k / 16u) * (n / 16u) * (8u * k2);
        std::vector<uint16_t> tr(n_i16);
        for (uint16_t &x : tr) x = static_cast<uint16_t>(rng_u32() & 0xffffu);
        std::vector<uint16_t> suh(k), svh(n);
        for (uint32_t i = 0; i < k; ++i) suh[i] = exl3_f32_to_f16(rng_u(-sc_u, sc_u));
        for (uint32_t i = 0; i < n; ++i) svh[i] = exl3_f32_to_f16(rng_u(-sc_v, sc_v));
        const int32_t tag = 1;
        shard.add(base + ".trellis", "I16",
                  {static_cast<int64_t>(k / 16u), static_cast<int64_t>(n / 16u), static_cast<int64_t>(8u * k2)},
                  tr.data(), tr.size() * sizeof(uint16_t));
        shard.add(base + ".suh", "F16", {static_cast<int64_t>(k)}, suh.data(), suh.size() * sizeof(uint16_t));
        shard.add(base + ".svh", "F16", {static_cast<int64_t>(n)}, svh.data(), svh.size() * sizeof(uint16_t));
        shard.add(base + ".mul1", "I32", {}, &tag, sizeof(tag));
        wmap.emplace_back(base + ".trellis", sname);
        wmap.emplace_back(base + ".suh", sname);
        wmap.emplace_back(base + ".svh", sname);
        wmap.emplace_back(base + ".mul1", sname);
    };

    // Orthogonal embeddings for tokens 0..4 so layer-0 router cleanly steers specific expert pairs!
    {
        std::vector<uint16_t> emb(static_cast<size_t>(V) * E);
        for (uint32_t t = 0; t < V; ++t) {
            for (uint32_t c = 0; c < E; ++c) {
                float v = rng_u(-0.02f, 0.02f);
                if (t < 5u && c == t) v = 3.0f;
                emb[static_cast<size_t>(t) * E + c] = exl3_f32_to_bf16(v);
            }
        }
        shard.add("embed.weight", "BF16", {static_cast<int64_t>(V), static_cast<int64_t>(E)},
                  emb.data(), emb.size() * sizeof(uint16_t));
        wmap.emplace_back("embed.weight", sname);
    }
    add_bf16("norm.weight", {static_cast<int64_t>(E)}, 0.01f, 1.0f);
    add_exl3("head", E, V, 8u, 0.25f, 0.25f);

    for (uint32_t il = 0u; il < nl; ++il) {
        const std::string lp = "layers." + std::to_string(il) + ".";
        add_bf16(lp + "attn_norm.weight", {static_cast<int64_t>(E)}, 0.01f, 1.0f);
        add_bf16(lp + "ffn_norm.weight", {static_cast<int64_t>(E)}, 0.01f, 1.0f);
        add_f32(lp + "hc_attn_fn", {static_cast<int64_t>(HC * HC + 2u * HC), static_cast<int64_t>(HC * E)}, 0.005f);
        add_f32(lp + "hc_attn_base", {static_cast<int64_t>(HC * HC + 2u * HC)}, 0.01f);
        add_f32(lp + "hc_attn_scale", {3}, 0.01f, 0.05f);
        add_f32(lp + "hc_ffn_fn", {static_cast<int64_t>(HC * HC + 2u * HC), static_cast<int64_t>(HC * E)}, 0.005f);
        add_f32(lp + "hc_ffn_base", {static_cast<int64_t>(HC * HC + 2u * HC)}, 0.01f);
        add_f32(lp + "hc_ffn_scale", {3}, 0.01f, 0.05f);

        add_exl3(lp + "attn.wq_a", E, QR, 8u, 0.05f, 0.05f);
        add_bf16(lp + "attn.q_norm.weight", {static_cast<int64_t>(QR)}, 0.01f, 1.0f);
        add_exl3(lp + "attn.wq_b", QR, H * HD, 8u, 0.05f, 0.05f);
        add_exl3(lp + "attn.wkv", E, HD, 8u, 0.05f, 0.05f);
        add_bf16(lp + "attn.kv_norm.weight", {static_cast<int64_t>(HD)}, 0.01f, 1.0f);
        add_f32(lp + "attn.attn_sink", {static_cast<int64_t>(H)}, 0.02f);
        for (uint32_t gi = 0u; gi < OG; ++gi) {
            add_exl3(lp + "attn.wo_a.slice." + std::to_string(gi), OA_PER, OL, 8u, 0.03f, 0.03f);
        }
        // Keep layer-0 attention residual tiny so token embedding direction drives layer-0 router cleanly.
        add_exl3(lp + "attn.wo_b", OA_TOT, E, 8u, (il == 0u) ? 0.002f : 0.05f, (il == 0u) ? 0.002f : 0.05f);

        if (il == 0u && ne >= 8u) {
            // Deterministic layer-0 router:
            //   tok 0 -> experts (0, 1) [A, B]
            //   tok 1 -> experts (1, 2) [B, C]
            //   tok 2 -> experts (2, 3)
            //   tok 3 -> experts (4, 5)
            //   tok 4 -> experts (6, 7)
            std::vector<uint16_t> gw(static_cast<size_t>(ne) * E, exl3_f32_to_f16(0.0f));
            auto set_gw = [&](uint32_t e, uint32_t dim, float v) {
                gw[static_cast<size_t>(e) * E + dim] = exl3_f32_to_f16(v);
            };
            set_gw(0u, 0u, 4.0f); set_gw(1u, 0u, 4.0f);
            set_gw(1u, 1u, 4.0f); set_gw(2u, 1u, 4.0f);
            set_gw(2u, 2u, 4.0f); set_gw(3u, 2u, 4.0f);
            set_gw(4u, 3u, 4.0f); set_gw(5u, 3u, 4.0f);
            set_gw(6u, 4u, 4.0f); set_gw(7u, 4u, 4.0f);
            shard.add(lp + "ffn.gate.weight", "F16", {static_cast<int64_t>(ne), static_cast<int64_t>(E)},
                      gw.data(), gw.size() * sizeof(uint16_t));
            wmap.emplace_back(lp + "ffn.gate.weight", sname);
            std::vector<uint16_t> gb(ne, exl3_f32_to_f16(0.0f));
            shard.add(lp + "ffn.gate.bias", "F16", {static_cast<int64_t>(ne)}, gb.data(), gb.size() * sizeof(uint16_t));
            wmap.emplace_back(lp + "ffn.gate.bias", sname);
        } else {
            add_f16(lp + "ffn.gate.weight", {static_cast<int64_t>(ne), static_cast<int64_t>(E)}, 0.1f);
            add_f16(lp + "ffn.gate.bias", {static_cast<int64_t>(ne)}, 0.05f);
        }

        add_exl3(lp + "ffn.shared_experts.w1", E, FF, 8u, 0.10f, 0.10f);
        add_exl3(lp + "ffn.shared_experts.w3", E, FF, 8u, 0.10f, 0.10f);
        add_exl3(lp + "ffn.shared_experts.w2", FF, E, 8u, 0.10f, 0.10f);

        const uint32_t exp_k2 = (layer_k2 != nullptr && il < layer_k2->size() && (*layer_k2)[il] > 0u)
                                    ? (*layer_k2)[il]
                                    : 6u;
        for (uint32_t e = 0u; e < ne; ++e) {
            const std::string eb = lp + "ffn.experts." + std::to_string(e) + ".";
            // Give each expert large, distinct scale signs so any slot aliasing produces huge divergence!
            const float amp = 0.25f + 0.06f * static_cast<float>(e);
            add_exl3(eb + "w1", E, FF, exp_k2, amp, amp);
            add_exl3(eb + "w3", E, FF, exp_k2, amp, amp);
            add_exl3(eb + "w2", FF, E, exp_k2, amp, amp);
        }
    }

    shard.write(dir / sname);
    {
        std::ofstream idxf(dir / "model.safetensors.index.json", std::ios::trunc);
        idxf << "{\"metadata\":{\"total_size\":0},\"weight_map\":{\n";
        for (size_t i = 0u; i < wmap.size(); ++i) {
            if (i > 0u) idxf << ",\n";
            idxf << "  \"" << wmap[i].first << "\": \"" << wmap[i].second << "\"";
        }
        idxf << "\n}}\n";
    }
}

void test_ds4_exl3_slot_reservation_chunking_and_tp_rollback() {
    ScopedEnv e_devs("Q4_EMU_DEVICES", "2");
    ScopedEnv e_mem("Q4_EMU_MEM_MB", "16384");  // 16 GiB small-VRAM GPUs -> scratch chunk cap 1024
    ScopedEnv e_nog("MAYA_Q4_GPU_GRAPH", "0");  // Exl3EmuDevOps intercepts ds4_ext outside EMU stream capture
    ScopedEnv e_wd("MAYA_Q4_WATCHDOG_S", "600");  // avoid false 30s timeout on slow CPU-EMU / TSan
#if defined(__SANITIZE_THREAD__)
    constexpr bool kUnderTsan = true;
#elif defined(__has_feature)
#  if __has_feature(thread_sanitizer)
    constexpr bool kUnderTsan = true;
#  else
    constexpr bool kUnderTsan = false;
#  endif
#else
    constexpr bool kUnderTsan = false;
#endif

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() /
        ("maya_p6_r6_ds4_exl3_" + std::to_string(reinterpret_cast<uintptr_t>(&e_devs)));
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    build_tiny_ds4_exl3_dir(tmp_dir, /*nl=*/2u, /*ne=*/8u);

    // Expert profile seeding expert 0 (A) in layer 0 with highest count (prior 1 pick on preload).
    const std::filesystem::path prof_path = tmp_dir / "expert-profile-ds4.bin";
    {
        std::vector<uint32_t> counts(16u, 1u);
        counts[0] = 10000u;  // layer 0, expert 0 (A) is profiled #1 hot resident
        counts[2] = 5000u;   // layer 0, expert 2 (C) is profiled #2 hot resident (for 2-slot tests)
        std::ofstream pf(prof_path, std::ios::binary | std::ios::trunc);
        pf.write(reinterpret_cast<const char *>(counts.data()),
                 static_cast<std::streamsize>(counts.size() * sizeof(uint32_t)));
    }

    struct CleanupGuard {
        std::filesystem::path p;
        ~CleanupGuard() {
            std::error_code e;
            std::filesystem::remove_all(p, e);
        }
    } cleanup{tmp_dir};

    auto src = maya::loader::gguf_source::open(tmp_dir.string());
    const auto reg = maya::loader::builtin_registry({});
    maya_file_view view{};
    view.struct_size  = sizeof(view);
    view.format       = "gguf";
    view.architecture = src->architecture().c_str();
    const auto mod    = reg.select(view);
    auto mfiles       = maya::loader::make_model_files(*src);
    auto inst         = maya::loader::create(mod, nullptr, &mfiles->files);
    auto geom         = maya::loader::read_geometry(*src);
    auto binder       = std::make_unique<maya::loader::role_binder>(*src, mfiles->files.n_layer);
    require(binder->bind(mod, inst.get(), geom) == 0,
            "DS4 EXL3: binder.bind succeeded (" + binder->error() + ")");

    // -------------------------------------------------------------------------
    // Part A (P0): Exact 1-slot & 2-slot prompt parity vs fixed-placement reference
    // Counterexample: A profiled (1 prior) + 256 routes, B (4 single-token misses) + 256 routes
    // in a 1024-token step (tied highest multiplicity, A < B by ID), grouped & ungrouped + repeatable + decode packing.
    // -------------------------------------------------------------------------
    {
        const uint32_t pair_reps = kUnderTsan ? 1u : 256u;
        std::vector<uint32_t> prompt1024;
        prompt1024.reserve(pair_reps * 4u);
        for (uint32_t i = 0u; i < pair_reps; ++i) prompt1024.push_back(0u);  // routes to (A=0, B=1)
        for (uint32_t i = 0u; i < pair_reps; ++i) prompt1024.push_back(2u);  // routes to (2, 3)
        for (uint32_t i = 0u; i < pair_reps; ++i) prompt1024.push_back(3u);  // routes to (4, 5)
        for (uint32_t i = 0u; i < pair_reps; ++i) prompt1024.push_back(4u);  // routes to (6, 7)
        const uint32_t tok_b = 1u;  // routes to (B=1, C=2)

        auto run_slot_case = [&](uint32_t vram_cap, bool repeatable, bool grouped_pf, bool cpu_lane,
                                 std::vector<float> &logits_all_out, std::vector<float> &logits_t1_out,
                                 uint32_t *active_slots_out = nullptr, uint32_t *stream_slots_out = nullptr) {
            ScopedEnv e_gpf("MAYA_DS4_EXL3_GROUPED_PF", grouped_pf ? "1" : "0");
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = repeatable;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            maya::e2e::gpu_model gm(mod, inst.get(), *src, *binder, 2u, geom, ops, 0, repeatable);
            gm.set_cpu_ram_lane(cpu_lane, 2);
            gm.set_expert_profile(prof_path.string());
            gm.set_ds4_exl3_vram_slots_cap(vram_cap);
            gm.set_planned_prefill_chunk(1024u);
            gm.preload_weights();
            gm.prepopulate_ds4_exl3_expert_cache();
            if (active_slots_out) *active_slots_out = gm.ds4_exl3_active_vram_slots();
            if (stream_slots_out) *stream_slots_out = gm.ds4_exl3_stream_slot_count();

            // 4 single-token misses for B (tok_b -> {1, 2}): B accumulates 4 picks without replacing profiled A!
            for (int k = 0; k < 4; ++k) {
                (void) gm.forward(&tok_b, 1u);
            }
            // Prompt step where A=0 and B=1 tie at pair_reps routes (A -> pair_reps+1, B -> pair_reps+4).
            // Use forward_all so we verify EVERY affected A+B row [0..pair_reps) and all subsequent rows directly!
            logits_all_out.clear();
            gm.forward_all(prompt1024.data(), static_cast<uint32_t>(prompt1024.size()),
                           /*record_window=*/false, &logits_all_out, nullptr);
            // Follow-up T=1 decode routing to (A=0, B=1) to verify decode packing slot reservation too.
            const uint32_t tok_ab = 0u;
            logits_t1_out = gm.forward(&tok_ab, 1u);
        };

        // Independent fixed-placement references: cap=18. The 2-layer x 8-expert stage clamps total
        // pool slots to 16 stage experts before deducting 2 stream slots, leaving 14 resident VRAM slots
        // + 2 stream slots (deterministic placement with CPU fallback for any remaining cold experts).
        // Layer-0 EXL3 GPU vs CPU-cold FP32 accumulation differs by at most 1-2 ULPs (<= 7.6e-6 on
        // y_max ~ 41), which Layer 1 (amp = 0.67) can amplify to <= 3e-4 (per-row cos > 0.999999),
        // whereas any slot aliasing or silent eviction diverges by > 0.05 (cos < 0.99).
        std::vector<float> ref_rep_all, ref_rep_t1;
        uint32_t ref_active = 0u, ref_stream = 0u;
        run_slot_case(/*vram_cap=*/18u, /*repeatable=*/true, /*grouped_pf=*/false, /*cpu_lane=*/true,
                      ref_rep_all, ref_rep_t1, &ref_active, &ref_stream);
        require(ref_active == 14u && ref_stream == 2u &&
                    ref_rep_all.size() == prompt1024.size() * 128u,
                "P0 EXL3 Part A reference cap=18 yields exact 14 resident + 2 stream slots and full prompt rows");
        std::vector<float> ref_nonrep_all, ref_nonrep_t1;
        run_slot_case(/*vram_cap=*/18u, /*repeatable=*/false, /*grouped_pf=*/false, /*cpu_lane=*/true,
                      ref_nonrep_all, ref_nonrep_t1);

        struct SlotTestCfg {
            const char *label;
            uint32_t    cap;
            bool        repeatable;
            bool        grouped;
            bool        cpu_lane;
            bool        tsan_run;
        };
        const SlotTestCfg cfgs[] = {
            {"1-slot(cap=1, 0 stream) non-rep grouped CPU-cold", 1u, false, true, true, true},
            {"1-slot(cap=1, 0 stream) non-rep ungrouped CPU-cold", 1u, false, false, true, true},
            {"1-slot(cap=2, 1 stream) non-rep grouped CPU-cold", 2u, false, true, true, false},
            {"1-slot(cap=2, 1 stream) non-rep ungrouped CPU-cold", 2u, false, false, true, false},
            {"2-slot(cap=3, 1 stream) non-rep grouped CPU-cold", 3u, false, true, true, false},
            {"2-slot(cap=4, 2 stream) non-rep ungrouped CPU-cold", 4u, false, false, true, false},
            {"1-slot(cap=2, 1 stream) repeatable grouped", 2u, true, true, true, false},
            {"1-slot(cap=1, 0 stream) non-rep no-CPU-cold (decode & prompt overflow)", 1u, false, false, false, false},
        };
        const size_t ab_floats = static_cast<size_t>(pair_reps) * 128u;
        const size_t n_prompt_rows = prompt1024.size();
        for (const auto &c : cfgs) {
            if (kUnderTsan && !c.tsan_run) continue;
            std::vector<float> got_all, got_t1;
            run_slot_case(c.cap, c.repeatable, c.grouped, c.cpu_lane, got_all, got_t1);
            const auto &same_all = c.repeatable ? ref_rep_all : ref_nonrep_all;
            const auto &same_t1  = c.repeatable ? ref_rep_t1 : ref_nonrep_t1;
            require(got_all.size() == same_all.size(),
                    std::string("P0 EXL3 slot reservation row count [") + c.label + "]");
            const float d_ab_same   = max_abs_diff(same_all.data(), got_all.data(), ab_floats);
            const float d_all_same  = max_abs_diff(same_all.data(), got_all.data(), same_all.size());
            const float dt1_same    = max_abs_diff(same_t1.data(), got_t1.data(), same_t1.size());
            const double cos_same   = min_row_cosine(same_all.data(), got_all.data(), n_prompt_rows, 128u);
            const float d_ab_rep    = max_abs_diff(ref_rep_all.data(), got_all.data(), ab_floats);
            const float d_all_rep   = max_abs_diff(ref_rep_all.data(), got_all.data(), ref_rep_all.size());
            const double cos_rep    = min_row_cosine(ref_rep_all.data(), got_all.data(), n_prompt_rows, 128u);
            require(d_ab_same < 5e-4f && d_all_same < 5e-4f && dt1_same < 1e-4f && cos_same > 0.999999 &&
                        d_ab_rep < 5e-4f && d_all_rep < 5e-4f && cos_rep > 0.999999,
                    std::string("P0 EXL3 slot reservation parity [") + c.label +
                        "] d_ab=" + std::to_string(d_ab_same) + " d_all=" + std::to_string(d_all_same) +
                        " dt1=" + std::to_string(dt1_same) + " d_rep=" + std::to_string(d_all_rep) +
                        " min_cos=" + std::to_string(cos_same));
        }
    }

    // -------------------------------------------------------------------------
    // Part B (P1): DS4 EXL3 scratch sub-chunking (<= 1024) on BOTH solo forward_all
    // AND plain 2-stage pipeline (without active TP group) for 1023, 1024, 1025, 4095, 4096 rows.
    // -------------------------------------------------------------------------
    {
        const std::vector<uint32_t> row_counts = kUnderTsan
            ? std::vector<uint32_t>{3u}
            : std::vector<uint32_t>{1023u, 1024u, 1025u, 4095u, 4096u};
        const uint32_t planned_chunk = kUnderTsan ? 2u : 4096u;
        const uint32_t expected_cap  = kUnderTsan ? 2u : 1024u;
        bool solo_all_ok = true;
        bool pipe_ok     = true;
        for (uint32_t n_rows : row_counts) {
            std::vector<uint32_t> toks(n_rows);
            for (uint32_t i = 0u; i < n_rows; ++i) toks[i] = i % 5u;

            // B1: Solo forward_all (logits_mode::all, record_window=false) with planned_prefill_chunk capped on 16 GiB.
            {
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0};
                gopt.repeatable = true;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                maya::e2e::gpu_model gm(mod, inst.get(), *src, *binder, 2u, geom, ops, 0, true);
                gm.set_cpu_ram_lane(true, 2);
                gm.set_planned_prefill_chunk(planned_chunk);
                gm.preload_weights();

                std::vector<float> all_logits;
                std::vector<int32_t> all_argmax;
                gm.forward_all(toks.data(), n_rows, /*record_window=*/false, &all_logits, &all_argmax);
                const uint32_t max_exec = gm.ds4_exl3_max_exec_chunk();
                if (gm.position() != n_rows ||
                    all_logits.size() != static_cast<size_t>(n_rows) * 128u ||
                    all_argmax.size() != n_rows ||
                    max_exec == 0u || max_exec > expected_cap) {
                    solo_all_ok = false;
                }
            }

            // B2: Plain 2-stage pipeline (without active TP group) with planned_prefill_chunk capped on 16 GiB.
            {
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0, 1};
                gopt.repeatable = true;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                auto s0 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, *binder, 2u, geom, ops, 0, true);
                auto s1 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, *binder, 2u, geom, ops, 1, true);
                s0->set_cpu_ram_lane(true, 2);
                s1->set_cpu_ram_lane(true, 2);
                s0->set_planned_prefill_chunk(planned_chunk);
                s1->set_planned_prefill_chunk(planned_chunk);
                s0->set_stage_roles(0u, 1u, /*is_first=*/true, /*is_last=*/false, /*holds_head=*/false);
                s1->set_stage_roles(1u, 2u, /*is_first=*/false, /*is_last=*/true, /*holds_head=*/true);

                std::vector<float> last_logits;
                maya::e2e::multi_stage_exec_options mopt{};
                mopt.ping_pong_min_tokens = 64u;
                mopt.ds4_cand_stage       = 1;
                maya::e2e::run_multistage_step(ops, {s0.get(), s1.get()}, {0, 1},
                                               toks.data(), n_rows, /*want_argmax=*/false, /*want_logits=*/true,
                                               nullptr, &last_logits, mopt);
                const uint32_t m0 = s0->ds4_exl3_max_exec_chunk();
                const uint32_t m1 = s1->ds4_exl3_max_exec_chunk();
                if (s0->position() != n_rows || s1->position() != n_rows ||
                    last_logits.size() != 128u || !std::isfinite(last_logits[0]) ||
                    m0 == 0u || m0 > expected_cap || m1 == 0u || m1 > expected_cap) {
                    pipe_ok = false;
                }
            }
        }
        require(solo_all_ok,
                "P1 DS4 EXL3 solo forward_all respects <= 1024 scratch bound and exact lengths/positions for 1023..4096 rows");
        require(pipe_ok,
                "P1 DS4 EXL3 plain 2-stage pipeline respects <= 1024 scratch bound and exact positions for 1023..4096 rows");
    }

    // -------------------------------------------------------------------------
    // Part C (P2): Direct-API TP sub-chunk whole-step preflight (bad tail at idx 1024)
    // AND late child-2 head failure boundary rollback + zero partial output.
    // -------------------------------------------------------------------------
    {
        q4::gpu_backend_options gopt{};
        gopt.devices    = {0, 1};
        gopt.repeatable = true;
        Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));

        const uint32_t tp_planned_chunk = kUnderTsan ? 2u : 4096u;  // Release capped to 1024 on 16 GiB; TSan uses 2+1
        const uint32_t tp_late_len      = kUnderTsan ? 3u : 1025u;
        const uint32_t tp_prefix_len    = kUnderTsan ? 2u : 4u;
        auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, *binder, 2u, geom, ops, 0, true);
        auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, *binder, 2u, geom, ops, 1, true);
        for (uint32_t r = 0u; r < 2u; ++r) {
            maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
            mr->set_cpu_ram_lane(true, 2);
            mr->set_planned_prefill_chunk(tp_planned_chunk);
            maya::e2e::gpu_model::tp_rank_config rcfg{};
            rcfg.tp_degree                = 2u;
            rcfg.tp_rank                  = r;
            rcfg.tp_devices               = {0, 1};
            rcfg.homogeneous              = true;
            rcfg.replicate_shared_experts = true;
            mr->configure_tp(rcfg);
            mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
        }
        maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/true, 1024u * 128u);
        maya::e2e::ds4_tp_stage_exec st{};
        st.ranks       = {m0.get(), m1.get()};
        st.devs        = {0, 1};
        st.layer_begin = 0u;
        st.layer_end   = 2u;
        st.holds_head  = true;
        st.comm        = &comm;

        // Establish non-zero outer call boundary pos0 = tp_prefix_len (4 in Release, 2 under TSan).
        const uint32_t prefix4[4] = {0u, 1u, 2u, 3u};
        std::vector<float> base_logits;
        maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, prefix4, tp_prefix_len, false, false, true, nullptr, &base_logits);
        require(m0->position() == tp_prefix_len && m1->position() == tp_prefix_len,
                "P2 DS4 TP setup committed prefix pos0");

        // C1: Bad-tail 1,025 tokens with ONLY final token out-of-vocab (>= 128) MUST throw BEFORE child 1 mutates!
        std::vector<uint32_t> bad_tail(1025u, 0u);
        bad_tail[1024] = 999u;
        std::vector<float> bad_logits;
        std::vector<int32_t> bad_argmax;
        bool bad_threw = false;
        try {
            maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, bad_tail.data(), 1025u,
                                                  /*all_logits=*/true, /*want_argmax=*/false, /*want_logits=*/true,
                                                  nullptr, &bad_logits, &bad_argmax);
        } catch (const std::exception &) {
            bad_threw = true;
        }
        require(bad_threw && m0->position() == tp_prefix_len && m1->position() == tp_prefix_len &&
                    bad_logits.empty() && bad_argmax.empty(),
                "P2 DS4 TP bad-tail (1025 tokens, OOV at 1024) throws with zero committed prefix and zero partial output");

        // C2: Late child-2 LM-head failure MUST restore outer boundary pos0 and withhold partial output!
        std::vector<uint32_t> valid_late(tp_late_len, 1u);
        m0->set_test_fail_ds4_tp_head_after(1);  // child 1 succeeds at head; child 2 (1 tok) fails at head!
        std::vector<float> late_logits;
        std::vector<int32_t> late_argmax;
        bool late_threw = false;
        try {
            maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, valid_late.data(), tp_late_len,
                                                  /*all_logits=*/true, /*want_argmax=*/false, /*want_logits=*/true,
                                                  nullptr, &late_logits, &late_argmax);
        } catch (const std::exception &) {
            late_threw = true;
        }
        require(late_threw && m0->position() == tp_prefix_len && m1->position() == tp_prefix_len &&
                    late_logits.empty() && late_argmax.empty(),
                "P2 DS4 TP late child-2 head failure restores exact outer boundary pos0 and withholds partial output");

        // Verify subsequent valid decode at pos0 still succeeds cleanly after rollback!
        const uint32_t tok_after = 2u;
        std::vector<float> after_logits;
        maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_after, 1u, false, false, true, nullptr, &after_logits);
        require(m0->position() == tp_prefix_len + 1u && m1->position() == tp_prefix_len + 1u &&
                    after_logits.size() == 128u && std::isfinite(after_logits[0]),
                "P2 DS4 TP group remains coherent and usable after late sub-chunk rollback");
    }

    // -------------------------------------------------------------------------
    // Part D (R7 Finding 1, P0): 2-rank sliced EXL3 TP (n_ff=256, two 128-wide slices,
    // use_cpu_for_cold=true) consensus, zero-capacity alignment, and post-borrow alignment.
    // Covers (1,2), (2,1), (0,2), (2,0), post-borrow availability (both n_ff=256 and uneven
    // n_ff=384 borrow plan alignment), and non-repeatable all-reserved + asymmetric residency
    // fallback. Every affected row of the full output is asserted against a solo full-output ref.
    // -------------------------------------------------------------------------
    {
        const std::filesystem::path tmp_dir_256 =
            std::filesystem::temp_directory_path() /
            ("maya_p6_r7_ds4_exl3_sliced256_" + std::to_string(reinterpret_cast<uintptr_t>(&e_devs)));
        std::filesystem::remove_all(tmp_dir_256, ec);
        build_tiny_ds4_exl3_dir(tmp_dir_256, /*nl=*/2u, /*ne=*/8u, /*ff=*/256u);
        CleanupGuard cleanup256{tmp_dir_256};

        const std::filesystem::path prof_a_path = tmp_dir_256 / "expert-profile-ds4-a.bin";
        const std::filesystem::path prof_c_path = tmp_dir_256 / "expert-profile-ds4-c.bin";
        {
            std::vector<uint32_t> cnt_a(16u, 1u);
            cnt_a[0] = 10000u;  // layer 0, expert 0 (A) #1 hot
            cnt_a[2] = 5000u;   // layer 0, expert 2 (C) #2 hot
            std::ofstream pf(prof_a_path, std::ios::binary | std::ios::trunc);
            pf.write(reinterpret_cast<const char *>(cnt_a.data()),
                     static_cast<std::streamsize>(cnt_a.size() * sizeof(uint32_t)));
        }
        {
            std::vector<uint32_t> cnt_c(16u, 1u);
            cnt_c[2] = 10000u;  // layer 0, expert 2 (C) #1 hot (asymmetric vs rank 0)
            cnt_c[4] = 5000u;   // layer 0, expert 4 #2 hot
            std::ofstream pf(prof_c_path, std::ios::binary | std::ios::trunc);
            pf.write(reinterpret_cast<const char *>(cnt_c.data()),
                     static_cast<std::streamsize>(cnt_c.size() * sizeof(uint32_t)));
        }

        auto src256    = maya::loader::gguf_source::open(tmp_dir_256.string());
        auto mfiles256 = maya::loader::make_model_files(*src256);
        auto inst256   = maya::loader::create(mod, nullptr, &mfiles256->files);
        auto geom256   = maya::loader::read_geometry(*src256);
        auto binder256 = std::make_unique<maya::loader::role_binder>(*src256, mfiles256->files.n_layer);
        require(binder256->bind(mod, inst256.get(), geom256) == 0,
                "R7-F1 sliced EXL3 (n_ff=256): binder.bind succeeded");

        // 4 rows (repeatable) / 16 rows (non-rep borrow >= 16 threshold) under TSan for fast race checks;
        // 256 rows in Release (64 reps x 4 pairs -> >= 256 threshold and M=64 >= stream_min_m=6).
        const uint32_t sl_reps_rep    = kUnderTsan ? 1u : 64u;
        const uint32_t sl_reps_nonrep = kUnderTsan ? 4u : 64u;
        auto make_sl_prompt = [](uint32_t reps) {
            std::vector<uint32_t> p;
            p.reserve(reps * 4u);
            for (uint32_t i = 0u; i < reps; ++i) p.push_back(0u);  // A=0, B=1
            for (uint32_t i = 0u; i < reps; ++i) p.push_back(2u);  // C=2, D=3
            for (uint32_t i = 0u; i < reps; ++i) p.push_back(3u);  // E=4, F=5
            for (uint32_t i = 0u; i < reps; ++i) p.push_back(4u);  // G=6, H=7
            return p;
        };
        const std::vector<uint32_t> prompt_sl_rep    = make_sl_prompt(sl_reps_rep);
        const std::vector<uint32_t> prompt_sl_nonrep = make_sl_prompt(sl_reps_nonrep);
        const uint32_t tok_b  = 1u;  // {B=1, C=2}
        const uint32_t tok_ab = 0u;  // {A=0, B=1}

        auto run_solo_ref_256 = [&](uint32_t vram_cap, bool with_4_b_prefix, bool repeatable,
                                    const std::vector<uint32_t> &prompt_vec,
                                    std::vector<float> &ref_all_out, std::vector<float> &ref_t1_out) {
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = repeatable;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, repeatable);
            gm.set_cpu_ram_lane(true, 2);
            gm.set_expert_profile(prof_a_path.string());
            gm.set_ds4_exl3_vram_slots_cap(vram_cap);
            gm.set_planned_prefill_chunk(1024u);
            gm.preload_weights();
            gm.prepopulate_ds4_exl3_expert_cache();
            if (with_4_b_prefix) {
                for (int k = 0; k < 4; ++k) (void) gm.forward(&tok_b, 1u);
            }
            ref_all_out.clear();
            gm.forward_all(prompt_vec.data(), static_cast<uint32_t>(prompt_vec.size()),
                           /*record_window=*/false, &ref_all_out, nullptr);
            ref_t1_out = gm.forward(&tok_ab, 1u);
        };

        std::vector<float> ref_no_pre_all, ref_no_pre_t1;
        run_solo_ref_256(/*vram_cap=*/18u, /*with_4_b_prefix=*/false, /*repeatable=*/true,
                         prompt_sl_rep, ref_no_pre_all, ref_no_pre_t1);
        std::vector<float> ref_pre_nonrep_all, ref_pre_nonrep_t1;
        run_solo_ref_256(/*vram_cap=*/18u, /*with_4_b_prefix=*/true, /*repeatable=*/false,
                         prompt_sl_nonrep, ref_pre_nonrep_all, ref_pre_nonrep_t1);

        struct SlicedTpCase {
            const char *label;
            uint32_t    cap0;
            uint32_t    cap1;
            bool        repeatable;
            bool        with_4_b_prefix;
            bool        asym_profile;
            uint32_t    expect_res;
            uint32_t    expect_stream;
            bool        expect_borrow;
            bool        tsan_run;
        };
        const SlicedTpCase sliced_cases[] = {
            {"(1,2) repeatable sliced TP", 1u, 2u, true, false, false, 1u, 0u, false, true},
            {"(2,1) repeatable sliced TP", 2u, 1u, true, false, false, 1u, 0u, false, true},
            {"(0,2) repeatable zero-cap sliced TP", 0u, 2u, true, false, false, 0u, 0u, false, true},
            {"(2,0) repeatable zero-cap sliced TP", 2u, 0u, true, false, false, 0u, 0u, false, false},
            {"(4,3) non-rep post-borrow availability sliced TP", 4u, 3u, false, true, false, 2u, 1u, true, true},
            {"(1,2) non-rep all-reserved fallback sliced TP", 1u, 2u, false, true, false, 1u, 0u, false, false},
            {"(1,1) non-rep asymmetric residency consensus sliced TP", 1u, 1u, false, true, true, 1u, 0u, false, true},
        };

        std::vector<float> saved_12_all, saved_12_t1;
        std::vector<float> saved_02_all, saved_02_t1;
        for (const auto &tc : sliced_cases) {
            if (kUnderTsan && !tc.tsan_run) continue;
            const auto &prompt_sl    = tc.with_4_b_prefix ? prompt_sl_nonrep : prompt_sl_rep;
            const size_t sl_reps     = tc.with_4_b_prefix ? sl_reps_nonrep : sl_reps_rep;
            const size_t ab_sl_floats = sl_reps * 128u;
            const size_t sl_rows      = prompt_sl.size();
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0, 1};
            gopt.repeatable = tc.repeatable;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));

            auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                             geom256, ops, 0, tc.repeatable);
            auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                             geom256, ops, 1, tc.repeatable);
            for (uint32_t r = 0u; r < 2u; ++r) {
                maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                mr->set_cpu_ram_lane(true, 2);
                mr->set_expert_profile((tc.asym_profile && r == 1u) ? prof_c_path.string() : prof_a_path.string());
                mr->set_ds4_exl3_vram_slots_cap(r == 0u ? tc.cap0 : tc.cap1);
                mr->set_planned_prefill_chunk(1024u);
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree                = 2u;
                rcfg.tp_rank                  = r;
                rcfg.tp_devices               = {0, 1};
                rcfg.homogeneous              = true;
                rcfg.replicate_shared_experts = true;
                mr->configure_tp(rcfg);
                mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
            }
            // Use ExactFp64 AllReduce (repeatable=true on comm) so any doubled or dropped slice stands out cleanly.
            maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/true, 1024u * 128u);
            maya::e2e::ds4_tp_stage_exec st{};
            st.ranks       = {m0.get(), m1.get()};
            st.devs        = {0, 1};
            st.layer_begin = 0u;
            st.layer_end   = 2u;
            st.holds_head  = true;
            st.comm        = &comm;

            if (tc.with_4_b_prefix) {
                for (int k = 0; k < 4; ++k) {
                    std::vector<float> tmp_l;
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_b, 1u, false, false, true, nullptr, &tmp_l);
                }
            }
            std::vector<float> got_all;
            maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, prompt_sl.data(), static_cast<uint32_t>(prompt_sl.size()),
                                                  /*all_logits=*/true, /*want_argmax=*/false, /*want_logits=*/true,
                                                  nullptr, &got_all);
            std::vector<float> got_t1;
            maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_ab, 1u, false, false, true, nullptr, &got_t1);

            require(m0->ds4_exl3_tp_sliced() && m1->ds4_exl3_tp_sliced(),
                    std::string("R7-F1 sliced TP active [") + tc.label + "]");
            require(m0->ds4_exl3_active_vram_slots() == tc.expect_res &&
                        m1->ds4_exl3_active_vram_slots() == tc.expect_res &&
                        m0->ds4_exl3_stream_slot_count() == tc.expect_stream &&
                        m1->ds4_exl3_stream_slot_count() == tc.expect_stream,
                    std::string("R7-F1 aligned caps & stream slots [") + tc.label + "] r0=(" +
                        std::to_string(m0->ds4_exl3_active_vram_slots()) + "," +
                        std::to_string(m0->ds4_exl3_stream_slot_count()) + ") r1=(" +
                        std::to_string(m1->ds4_exl3_active_vram_slots()) + "," +
                        std::to_string(m1->ds4_exl3_stream_slot_count()) + ")");
            if (tc.expect_borrow) {
                require(m0->ds4_tp_borrowed_bytes() == 0u && m1->ds4_tp_borrowed_bytes() == 0u &&
                            m0->stats().ds4_tp_borrow_lends >= 1u && m1->stats().ds4_tp_borrow_lends >= 1u &&
                            m0->stats().ds4_tp_borrow_reclaims >= 1u && m1->stats().ds4_tp_borrow_reclaims >= 1u,
                        std::string("R7-F1 reversible prompt borrow+reclaim [") + tc.label + "]");
            }
            const auto &ref_solo_all = tc.with_4_b_prefix ? ref_pre_nonrep_all : ref_no_pre_all;
            const auto &ref_solo_t1  = tc.with_4_b_prefix ? ref_pre_nonrep_t1 : ref_no_pre_t1;
            require(got_all.size() == ref_solo_all.size() && got_t1.size() == ref_solo_t1.size(),
                    std::string("R7-F1 full output size [") + tc.label + "]");
            // Check EVERY affected row & follow-up decode against the full-output solo GPU reference
            // (Layer-0 1-2 ULP FP32 accumulation diff amplified through Layer 1 stays < 5e-4f with
            // per-row cosine > 0.999999; any dropped or doubled TP slice diverges by > 0.05).
            const float d_ab_solo   = max_abs_diff(ref_solo_all.data(), got_all.data(), ab_sl_floats);
            const float d_all_solo  = max_abs_diff(ref_solo_all.data(), got_all.data(), ref_solo_all.size());
            const float dt1_solo    = max_abs_diff(ref_solo_t1.data(), got_t1.data(), ref_solo_t1.size());
            const double cos_all    = min_row_cosine(ref_solo_all.data(), got_all.data(), sl_rows, 128u);
            const double cos_t1     = cosine_sim(ref_solo_t1.data(), got_t1.data(), 128u);
            require(d_ab_solo < 5e-4f && d_all_solo < 5e-4f && dt1_solo < 5e-4f &&
                        cos_all > 0.999999 && cos_t1 > 0.999999,
                    std::string("R7-F1 sliced TP full-output parity [") + tc.label + "] d_ab=" +
                        std::to_string(d_ab_solo) + " d_all=" + std::to_string(d_all_solo) +
                        " dt1=" + std::to_string(dt1_solo) + " min_cos=" + std::to_string(cos_all));
            if (tc.cap0 == 1u && tc.cap1 == 2u && tc.repeatable) {
                saved_12_all = got_all;
                saved_12_t1  = got_t1;
            } else if (tc.cap0 == 2u && tc.cap1 == 1u && tc.repeatable && !saved_12_all.empty()) {
                const float d_sym_all = max_abs_diff(saved_12_all.data(), got_all.data(), got_all.size());
                const float d_sym_t1  = max_abs_diff(saved_12_t1.data(), got_t1.data(), got_t1.size());
                require(d_sym_all < 1e-5f && d_sym_t1 < 1e-5f,
                        "R7-F1 (1,2) vs (2,1) rank-symmetry bit-exact parity d_all=" +
                            std::to_string(d_sym_all) + " dt1=" + std::to_string(d_sym_t1));
            } else if (tc.cap0 == 0u && tc.cap1 == 2u && tc.repeatable) {
                saved_02_all = got_all;
                saved_02_t1  = got_t1;
            } else if (tc.cap0 == 2u && tc.cap1 == 0u && tc.repeatable && !saved_02_all.empty()) {
                const float d_sym_all = max_abs_diff(saved_02_all.data(), got_all.data(), got_all.size());
                const float d_sym_t1  = max_abs_diff(saved_02_t1.data(), got_t1.data(), got_t1.size());
                require(d_sym_all < 1e-5f && d_sym_t1 < 1e-5f,
                        "R7-F1 (0,2) vs (2,0) zero-cap rank-symmetry bit-exact parity d_all=" +
                            std::to_string(d_sym_all) + " dt1=" + std::to_string(d_sym_t1));
            }
        }

        // Uneven sliced TP (n_ff=384 -> rank 0 gets 256 cols, rank 1 gets 128 cols) verifies
        // min_take borrow alignment when per-rank slot_bytes differ!
        {
            const std::filesystem::path tmp_dir_384 =
                std::filesystem::temp_directory_path() /
                ("maya_p6_r7_ds4_exl3_sliced384_" + std::to_string(reinterpret_cast<uintptr_t>(&e_devs)));
            std::filesystem::remove_all(tmp_dir_384, ec);
            build_tiny_ds4_exl3_dir(tmp_dir_384, /*nl=*/2u, /*ne=*/8u, /*ff=*/384u);
            CleanupGuard cleanup384{tmp_dir_384};

            auto src384    = maya::loader::gguf_source::open(tmp_dir_384.string());
            auto mfiles384 = maya::loader::make_model_files(*src384);
            auto inst384   = maya::loader::create(mod, nullptr, &mfiles384->files);
            auto geom384   = maya::loader::read_geometry(*src384);
            auto binder384 = std::make_unique<maya::loader::role_binder>(*src384, mfiles384->files.n_layer);
            require(binder384->bind(mod, inst384.get(), geom384) == 0,
                    "R7-F1 uneven sliced EXL3 (n_ff=384): binder.bind succeeded");

            std::vector<uint32_t> prompt16(16u, 0u);
            for (uint32_t i = 0u; i < 16u; ++i) prompt16[i] = i % 5u;

            std::vector<float> ref384_all;
            {
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0};
                gopt.repeatable = false;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                maya::e2e::gpu_model gm(mod, inst384.get(), *src384, *binder384, 2u, geom384, ops, 0, false);
                gm.set_cpu_ram_lane(true, 2);
                gm.set_ds4_exl3_vram_slots_cap(18u);
                gm.preload_weights();
                gm.forward_all(prompt16.data(), static_cast<uint32_t>(prompt16.size()),
                               /*record_window=*/false, &ref384_all, nullptr);
            }

            q4::gpu_backend_options gopt{};
            gopt.devices    = {0, 1};
            gopt.repeatable = false;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst384.get(), *src384, *binder384, 2u,
                                                             geom384, ops, 0, false);
            auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst384.get(), *src384, *binder384, 2u,
                                                             geom384, ops, 1, false);
            for (uint32_t r = 0u; r < 2u; ++r) {
                maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                mr->set_cpu_ram_lane(true, 2);
                mr->set_ds4_exl3_vram_slots_cap(8u);  // 6 resident + 2 stream on both ranks
                mr->set_planned_prefill_chunk(1024u);
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree                = 2u;
                rcfg.tp_rank                  = r;
                rcfg.tp_devices               = {0, 1};
                rcfg.homogeneous              = true;
                rcfg.replicate_shared_experts = true;
                mr->configure_tp(rcfg);
                mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
            }
            m0->preload_weights();
            m1->preload_weights();
            const uint64_t prompt_need16 = static_cast<uint64_t>(prompt16.size()) * 128u * sizeof(float) * 8u;
            const uint32_t plan0         = m0->ds4_tp_borrow_plan_slots(prompt_need16);
            const uint32_t plan1         = m1->ds4_tp_borrow_plan_slots(prompt_need16);
            require(plan0 > 0u && plan1 > plan0,
                    "R7-F1 uneven n_ff=384 borrow plans genuinely differ before min_take alignment (plan0=" +
                        std::to_string(plan0) + ", plan1=" + std::to_string(plan1) + ")");

            maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/true, 1024u * 128u);
            maya::e2e::ds4_tp_stage_exec st{};
            st.ranks       = {m0.get(), m1.get()};
            st.devs        = {0, 1};
            st.layer_begin = 0u;
            st.layer_end   = 2u;
            st.holds_head  = true;
            st.comm        = &comm;

            std::vector<float> got384_all;
            maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, prompt16.data(), static_cast<uint32_t>(prompt16.size()),
                                                  /*all_logits=*/true, /*want_argmax=*/false, /*want_logits=*/true,
                                                  nullptr, &got384_all);
            const float  d384   = max_abs_diff(ref384_all.data(), got384_all.data(), ref384_all.size());
            const double cos384 = min_row_cosine(ref384_all.data(), got384_all.data(), prompt16.size(), 128u);
            require(d384 < 5e-4f && cos384 > 0.999999 && m0->ds4_exl3_active_vram_slots() == 6u &&
                        m1->ds4_exl3_active_vram_slots() == 6u && m0->ds4_tp_borrowed_bytes() == 0u &&
                        m1->ds4_tp_borrowed_bytes() == 0u && m0->stats().ds4_tp_borrow_lends == 1u &&
                        m1->stats().ds4_tp_borrow_lends == 1u && m0->stats().ds4_tp_borrow_reclaims == 1u &&
                        m1->stats().ds4_tp_borrow_reclaims == 1u,
                    "R7-F1 uneven n_ff=384 aligned min_take borrow+reclaim & full-output parity d=" +
                        std::to_string(d384) + " min_cos=" + std::to_string(cos384));
        }

        // ---------------------------------------------------------------------
        // Part E (R7 Finding 2, P1): Unconditional RAII completion guard around every
        // ds4_cpu_async_.submit(...) under delayed CPU task + post-submit exception across:
        //   - decode (count == 1): scratch alloc throw & GPU op throw
        //   - grouped prompt (count > 1, GROUPED_PF=1): scratch alloc throw & GPU op throw
        //   - ungrouped prompt (count > 1, GROUPED_PF=0): scratch alloc throw & GPU op throw
        //   - late TP child (W == 2, sliced n_ff=256): post-submit throw in child 2 + rollback
        // Proves the worker thread finishes strictly BEFORE cpu_tasks is destroyed (0 TSan races).
        // ---------------------------------------------------------------------
        constexpr uint32_t kCpuDelayMs = kUnderTsan ? 2000u : 30u;
        // fail_mode: 0 = ds4_ext GPU op throw, 1 = device scratch alloc throw, 2 = elem GPU op throw.
        auto run_solo_unwind_case = [&](const char *label, uint32_t count, bool grouped_pf, int fail_mode,
                                        uint32_t vram_cap = 1u) {
            ScopedEnv e_gpf("MAYA_DS4_EXL3_GROUPED_PF", grouped_pf ? "1" : "0");
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = true;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, true);
            gm.set_cpu_ram_lane(true, 2);
            gm.set_expert_profile(prof_a_path.string());
            gm.set_ds4_exl3_vram_slots_cap(vram_cap);
            gm.set_planned_prefill_chunk(1024u);
            gm.preload_weights();
            gm.prepopulate_ds4_exl3_expert_cache();
            gm.set_test_ds4_cpu_async_delay_ms(kCpuDelayMs);

            if (fail_mode == 1) {
                ops.arm_fail_alloc_when_busy(&gm, /*dev=*/0, /*min_pos=*/0u);
            } else if (fail_mode == 2) {
                ops.arm_fail_elem_when_busy(&gm, /*dev=*/0, /*min_pos=*/0u);
            } else {
                ops.arm_fail_ds4_op_when_busy(&gm, /*dev=*/0, /*min_pos=*/0u);
            }
            std::vector<uint32_t> toks(count, 0u);  // routes every token to {A=0, B=1}
            bool threw = false;
            try {
                if (count == 1u) {
                    (void) gm.forward(toks.data(), 1u);
                } else {
                    std::vector<float> all_l;
                    gm.forward_all(toks.data(), count, /*record_window=*/false, &all_l, nullptr);
                }
            } catch (const std::exception &) {
                threw = true;
            }
            ops.disarm_injection();
            const bool idle_after      = gm.ds4_cpu_async_idle();
            const uint64_t comp_after  = gm.ds4_cpu_async_completed_jobs();
            const uint64_t comp_before = ops.completed_at_throw();
            require(threw && ops.injected_fired() && ops.observed_busy_at_throw() &&
                        idle_after && comp_after == comp_before + 1u,
                    std::string("R7-F2 RAII completion guard [") + label + "] threw=" +
                        std::to_string(threw) + " fired=" + std::to_string(ops.injected_fired()) +
                        " idle=" + std::to_string(idle_after) + " comp=" + std::to_string(comp_after) +
                        " vs before=" + std::to_string(comp_before));
        };

        run_solo_unwind_case("decode (count=1) post-submit GPU op throw", 1u, false, 0, 1u);
        run_solo_unwind_case("decode (count=1, 0-slot) post-submit elem copy throw", 1u, false, 2, 0u);
        run_solo_unwind_case("grouped prompt (count=4) post-submit alloc throw", 4u, true, 1, 1u);
        run_solo_unwind_case("grouped prompt (count=4) post-submit GPU op throw", 4u, true, 0, 1u);
        run_solo_unwind_case("ungrouped prompt (count=4) post-submit alloc throw", 4u, false, 1, 1u);
        run_solo_unwind_case("ungrouped prompt (count=4) post-submit GPU op throw", 4u, false, 0, 1u);

        // Late TP child (W == 2, sliced n_ff=256): child 1 (2 tokens) commits internally, child 2 (1 token)
        // launches delayed CPU cold expert on rank 0 and throws post-submit -> worker finishes strictly BEFORE
        // cpu_tasks destruction, mid-step poison triggers clean group reset recovery, zero partial output!
        {
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0, 1};
            gopt.repeatable = true;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                             geom256, ops, 0, true);
            auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                             geom256, ops, 1, true);
            for (uint32_t r = 0u; r < 2u; ++r) {
                maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                mr->set_cpu_ram_lane(true, 2);
                mr->set_expert_profile(prof_a_path.string());
                mr->set_ds4_exl3_vram_slots_cap(1u);
                mr->set_planned_prefill_chunk(2u);  // forces 3-token prompt to split into child 1 (2) + child 2 (1)
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree                = 2u;
                rcfg.tp_rank                  = r;
                rcfg.tp_devices               = {0, 1};
                rcfg.homogeneous              = true;
                rcfg.replicate_shared_experts = true;
                mr->configure_tp(rcfg);
                mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
            }
            maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/true, 1024u * 128u);
            maya::e2e::ds4_tp_stage_exec st{};
            st.ranks       = {m0.get(), m1.get()};
            st.devs        = {0, 1};
            st.layer_begin = 0u;
            st.layer_end   = 2u;
            st.holds_head  = true;
            st.comm        = &comm;

            // Establish outer boundary pos0 = 2.
            const uint32_t pre2[2] = {0u, 1u};
            std::vector<float> pre_l;
            maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, pre2, 2u, false, false, true, nullptr, &pre_l);
            require(m0->position() == 2u && m1->position() == 2u,
                    "R7-F2 late TP child setup committed pos0=2");

            m0->set_test_ds4_cpu_async_delay_ms(kCpuDelayMs);
            // Child 1 advances pos 2 -> 4; child 2 runs at pos == 4 and throws post-submit while rank 0 CPU async is busy!
            ops.arm_fail_ds4_op_when_busy(m0.get(), /*dev=*/0, /*min_pos=*/4u);
            const uint32_t late3[3] = {0u, 0u, 0u};
            std::vector<float> late_logits;
            bool threw = false;
            try {
                maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, late3, 3u,
                                                      /*all_logits=*/true, /*want_argmax=*/false, /*want_logits=*/true,
                                                      nullptr, &late_logits);
            } catch (const std::exception &) {
                threw = true;
            }
            ops.disarm_injection();
            m0->set_test_ds4_cpu_async_delay_ms(0u);
            const bool idle_after      = m0->ds4_cpu_async_idle();
            const uint64_t comp_after  = m0->ds4_cpu_async_completed_jobs();
            const uint64_t comp_before = ops.completed_at_throw();
            const uint32_t rec_pos     = m0->position();
            require(threw && ops.injected_fired() && ops.observed_busy_at_throw() &&
                        idle_after && comp_after == comp_before + 1u &&
                        m0->position() == m1->position() && (rec_pos == 0u || rec_pos == 2u) &&
                        late_logits.empty(),
                    "R7-F2 late TP child (W=2) post-submit throw joins CPU worker before unwind and recovers coherently (pos=" +
                        std::to_string(rec_pos) + ")");

            // Confirm the TP group remains coherent after recovery.
            std::vector<float> post_l;
            maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_ab, 1u, false, false, true, nullptr, &post_l);
            require(m0->position() == rec_pos + 1u && m1->position() == rec_pos + 1u &&
                        post_l.size() == 128u && std::isfinite(post_l[0]),
                    "R7-F2 late TP child (W=2) group remains coherent after post-submit unwind recovery");
        }

        // ---------------------------------------------------------------------
        // Part G (R8-1 P2 recovery gap): Exception-safe DS4_TP_BORROW reserve/guard/reclaim.
        //   - Rank-2 loan failure after Rank-1 loan in 2-rank sliced TP (n_ff=256):
        //     verifies Rank-1 is fully reclaimed, Rank-2 is untouched, counts/keys/lender limits
        //     match pre-loan snapshots, and subsequent full output matches solo reference.
        //   - Solo borrow failure + fatal reclaim failure quarantine (is_unusable()).
        // ---------------------------------------------------------------------
        {
            std::vector<uint32_t> prompt16(16u, 0u);
            for (uint32_t i = 0u; i < 16u; ++i) prompt16[i] = i % 5u;

            std::vector<float> ref_p16_all;
            {
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0};
                gopt.repeatable = false;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                gm.set_cpu_ram_lane(true, 2);
                gm.set_expert_profile(prof_a_path.string());
                gm.set_ds4_exl3_vram_slots_cap(18u);
                gm.set_planned_prefill_chunk(1024u);
                gm.preload_weights();
                gm.forward_all(prompt16.data(), static_cast<uint32_t>(prompt16.size()),
                               /*record_window=*/false, &ref_p16_all, nullptr);
            }

            // G1: Rank-2 loan failure recovery in 2-rank sliced EXL3 TP.
            {
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0, 1};
                gopt.repeatable = false;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                 geom256, ops, 0, false);
                auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                 geom256, ops, 1, false);
                for (uint32_t r = 0u; r < 2u; ++r) {
                    maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                    mr->set_cpu_ram_lane(true, 2);
                    mr->set_expert_profile(prof_a_path.string());
                    mr->set_ds4_exl3_vram_slots_cap(8u);  // 6 resident + 2 stream
                    mr->set_planned_prefill_chunk(1024u);
                    maya::e2e::gpu_model::tp_rank_config rcfg{};
                    rcfg.tp_degree                = 2u;
                    rcfg.tp_rank                  = r;
                    rcfg.tp_devices               = {0, 1};
                    rcfg.homogeneous              = true;
                    rcfg.replicate_shared_experts = true;
                    mr->configure_tp(rcfg);
                    mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
                }
                m0->preload_weights();
                m1->preload_weights();
                m0->prepopulate_ds4_exl3_expert_cache();
                m1->prepopulate_ds4_exl3_expert_cache();

                const uint32_t res_before_0   = m0->ds4_exl3_active_vram_slots();
                const uint32_t res_before_1   = m1->ds4_exl3_active_vram_slots();
                const auto     keys_before_0  = m0->ds4_exl3_resident_keys();
                const auto     keys_before_1  = m1->ds4_exl3_resident_keys();
                const uint64_t lim_before_0   = m0->ds4_tp_borrow_limit_bytes();
                const uint64_t lim_before_1   = m1->ds4_tp_borrow_limit_bytes();
                const uint64_t avail_before_0 = m0->ds4_tp_borrow_available_bytes();
                const uint64_t avail_before_1 = m1->ds4_tp_borrow_available_bytes();
                require(res_before_0 == 6u && res_before_1 == 6u && keys_before_0.size() == 6u &&
                            keys_before_1.size() == 6u && lim_before_0 > 0u && lim_before_1 > 0u &&
                            avail_before_0 == lim_before_0 && avail_before_1 == lim_before_1,
                        "R8-1 P2 pre-loan setup has 6 hot resident keys and full borrow limits on both ranks");

                maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/true, 1024u * 128u);
                maya::e2e::ds4_tp_stage_exec st{};
                st.ranks       = {m0.get(), m1.get()};
                st.devs        = {0, 1};
                st.layer_begin = 0u;
                st.layer_end   = 2u;
                st.holds_head  = true;
                st.comm        = &comm;

                // Inject allocation failure on Rank 2 (m1) after Rank 1 (m0) has already lent.
                m1->set_test_fail_ds4_tp_borrow_after(0);
                std::vector<float> failed_logits;
                bool threw_bad_alloc = false;
                try {
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, prompt16.data(),
                                                          static_cast<uint32_t>(prompt16.size()),
                                                          /*all_logits=*/true, /*want_argmax=*/false,
                                                          /*want_logits=*/true, nullptr, &failed_logits);
                } catch (const std::bad_alloc &) {
                    threw_bad_alloc = true;
                }
                const auto keys_after_0 = m0->ds4_exl3_resident_keys();
                const auto keys_after_1 = m1->ds4_exl3_resident_keys();
                require(threw_bad_alloc && failed_logits.empty() && m0->position() == 0u && m1->position() == 0u &&
                            !m0->is_unusable() && !m1->is_unusable() &&
                            m0->ds4_exl3_active_vram_slots() == res_before_0 &&
                            m1->ds4_exl3_active_vram_slots() == res_before_1 &&
                            m0->ds4_exl3_borrowed_slots() == 0u && m1->ds4_exl3_borrowed_slots() == 0u &&
                            m0->ds4_tp_borrowed_bytes() == 0u && m1->ds4_tp_borrowed_bytes() == 0u &&
                            m0->stats().ds4_tp_borrow_lends == 1u && m0->stats().ds4_tp_borrow_reclaims == 1u &&
                            m1->stats().ds4_tp_borrow_lends == 0u && m1->stats().ds4_tp_borrow_reclaims == 0u &&
                            m0->ds4_tp_borrow_limit_bytes() == lim_before_0 &&
                            m1->ds4_tp_borrow_limit_bytes() == lim_before_1 &&
                            m0->ds4_tp_borrow_available_bytes() == avail_before_0 &&
                            m1->ds4_tp_borrow_available_bytes() == avail_before_1 &&
                            keys_after_0 == keys_before_0 && keys_after_1 == keys_before_1,
                        "R8-1 P2 Rank-2 loan failure reclaims Rank-1 and restores exact counts, keys, and lender limits");

                // Subsequent valid full prompt must succeed with full-output parity.
                std::vector<float> ok_logits;
                maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, prompt16.data(),
                                                      static_cast<uint32_t>(prompt16.size()),
                                                      /*all_logits=*/true, /*want_argmax=*/false,
                                                      /*want_logits=*/true, nullptr, &ok_logits);
                const float d_rec   = max_abs_diff(ref_p16_all.data(), ok_logits.data(), ref_p16_all.size());
                const double c_rec  = min_row_cosine(ref_p16_all.data(), ok_logits.data(), prompt16.size(), 128u);
                const auto keys_fin0 = m0->ds4_exl3_resident_keys();
                const auto keys_fin1 = m1->ds4_exl3_resident_keys();
                require(m0->position() == 16u && m1->position() == 16u &&
                            ok_logits.size() == ref_p16_all.size() && d_rec < 5e-4f && c_rec > 0.999999 &&
                            m0->ds4_exl3_active_vram_slots() == 6u && m1->ds4_exl3_active_vram_slots() == 6u &&
                            m0->ds4_exl3_borrowed_slots() == 0u && m1->ds4_exl3_borrowed_slots() == 0u &&
                            m0->ds4_tp_borrowed_bytes() == 0u && m1->ds4_tp_borrowed_bytes() == 0u &&
                            !keys_fin0.empty() && keys_fin0.size() <= 6u &&
                            !keys_fin1.empty() && keys_fin1.size() <= 6u,
                        "R8-1 P2 subsequent full output after Rank-2 loan recovery matches reference d=" +
                            std::to_string(d_rec));
            }

            // G2: Solo borrow failure leaves cache intact + fatal reclaim failure marks model unusable.
            {
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0};
                gopt.repeatable = false;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                gm.set_cpu_ram_lane(true, 2);
                gm.set_expert_profile(prof_a_path.string());
                gm.set_ds4_exl3_vram_slots_cap(8u);
                gm.set_planned_prefill_chunk(1024u);
                gm.preload_weights();
                gm.prepopulate_ds4_exl3_expert_cache();

                const auto     solo_keys_before  = gm.ds4_exl3_resident_keys();
                const uint64_t solo_lim_before   = gm.ds4_tp_borrow_limit_bytes();
                gm.set_test_fail_ds4_tp_borrow_after(0);
                bool solo_borrow_threw = false;
                try {
                    (void) gm.forward(prompt16.data(), static_cast<uint32_t>(prompt16.size()));
                } catch (const std::exception &e) {
                    solo_borrow_threw = (std::string(e.what()).find("bad_alloc") != std::string::npos);
                }
                require(solo_borrow_threw && !gm.is_unusable() && gm.position() == 0u &&
                            gm.ds4_exl3_active_vram_slots() == 6u && gm.ds4_exl3_borrowed_slots() == 0u &&
                            gm.ds4_tp_borrowed_bytes() == 0u && gm.ds4_tp_borrow_limit_bytes() == solo_lim_before &&
                            gm.ds4_tp_borrow_available_bytes() == solo_lim_before &&
                            gm.ds4_exl3_resident_keys() == solo_keys_before,
                        "R8-1 P2 solo borrow allocation failure leaves model state and resident keys intact");

                // Fatal reclaim failure must quarantine the model as unusable.
                gm.set_test_fail_ds4_tp_reclaim_after(0);
                bool solo_reclaim_threw = false;
                try {
                    (void) gm.forward(prompt16.data(), static_cast<uint32_t>(prompt16.size()));
                } catch (const std::exception &) {
                    solo_reclaim_threw = true;
                }
                require(solo_reclaim_threw && gm.is_unusable(),
                        "R8-1 P2 fatal reclaim failure marks model unusable");
            }

            // G3: Sliced 2-rank EXL3 (n_ff=256) with explicit zero cap + MAYA_Q4_CPU_RAM_LANE=0
            // must also respect explicit CPU opt-out and reject cleanly.
            {
                ScopedEnv e_cpu_off("MAYA_Q4_CPU_RAM_LANE", "0");
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0, 1};
                gopt.repeatable = true;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                 geom256, ops, 0, true);
                auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                 geom256, ops, 1, true);
                for (uint32_t r = 0u; r < 2u; ++r) {
                    maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                    mr->set_ds4_exl3_vram_slots_cap(0u);
                    mr->set_planned_prefill_chunk(1024u);
                    maya::e2e::gpu_model::tp_rank_config rcfg{};
                    rcfg.tp_degree                = 2u;
                    rcfg.tp_rank                  = r;
                    rcfg.tp_devices               = {0, 1};
                    rcfg.homogeneous              = true;
                    rcfg.replicate_shared_experts = true;
                    mr->configure_tp(rcfg);
                    mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
                }
                maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/true, 1024u * 128u);
                maya::e2e::ds4_tp_stage_exec st{};
                st.ranks       = {m0.get(), m1.get()};
                st.devs        = {0, 1};
                st.layer_begin = 0u;
                st.layer_end   = 2u;
                st.holds_head  = true;
                st.comm        = &comm;

                std::vector<float> out_sl_zero;
                bool threw_sl = false;
                try {
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_ab, 1u, false, false, true, nullptr,
                                                          &out_sl_zero);
                } catch (const std::exception &) {
                    threw_sl = true;
                }
                require(threw_sl && out_sl_zero.empty() && m0->position() == 0u && m1->position() == 0u &&
                            m0->ds4_exl3_active_vram_slots() == 0u && m1->ds4_exl3_active_vram_slots() == 0u,
                        "R8-1 P0 sliced 2-rank EXL3 zero-cap under MAYA_Q4_CPU_RAM_LANE=0 rejects cleanly");
            }
        }

        // ---------------------------------------------------------------------
        // Part H (PR 1 + PR 2 static-skip): Pass 1 + Pass 2 cold-store population &
        // scoped release_exl3_range_cache hygiene.
        //   - !repeatable_ + sufficient budget (cap=6 -> 4 res = 2 static + 2 recent, 12 cold):
        //     Pass 1 copies 12 initially-cold experts AND Pass 2 copies ONLY the 2 evictable
        //     `recent` residents while SKIPPING the 2 permanently pinned `static` residents
        //     (14/16 in cold store); cache release fires ONLY for copied ranges, NEVER blanket
        //     release_all_exl3_caches().
        //   - repeatable_ == true: Pass 2 skipped (only 12/16 cold experts in cold store);
        //     0 release_exl3_range_cache calls on uncopied initially-VRAM experts!
        //   - !repeatable_ + tight budget (exhausts mid-Pass-2 AND exhausts mid-Pass-1):
        //     exact 1:1 match between copied experts and released ranges; 0 calls on uncopied
        //     ranges and 0 calls to release_all_exl3_caches().
        // ---------------------------------------------------------------------
        {
            ScopedEnv e_drop("MAYA_DS4_LOAD_DROP_CACHE", "1");
            ScopedEnv e_eager("MAYA_DS4_EXL3_EAGER_COLD", "1");
            ScopedEnv e_numa("MAYA_DS4_EXL3_NUMA_COPY", "1");
            ScopedEnv e_rc1("MAYA_DS4_RECENT", nullptr);
            ScopedEnv e_rc2("DS4_RECENT", nullptr);
            ScopedEnv e_pre1("MAYA_DS4_RECENT_PRESEED", nullptr);
            ScopedEnv e_pre2("DS4_RECENT_PRESEED", nullptr);

            struct RangeKey {
                uint32_t part = 0;
                uint64_t off  = 0;
                uint64_t len  = 0;
                bool operator==(const RangeKey &o) const noexcept {
                    return part == o.part && off == o.off && len == o.len;
                }
            };
            struct CacheObs {
                std::vector<RangeKey> ranges;
                uint64_t              all_calls = 0;
                static void on_range(uint32_t part, uint64_t off, uint64_t len, void *ctx) noexcept {
                    auto *self = static_cast<CacheObs *>(ctx);
                    try {
                        self->ranges.push_back(RangeKey{part, off, len});
                    } catch (...) {
                    }
                }
                static void on_all(void *ctx) noexcept {
                    ++static_cast<CacheObs *>(ctx)->all_calls;
                }
            };

            // Collect the exact (part, off, len) trellis ranges of all 16 (2L x 8E) experts in src256.
            std::vector<RangeKey> exp_ranges[2][8];
            for (uint32_t il = 0u; il < 2u; ++il) {
                const std::string gp = "blk." + std::to_string(il) + ".";
                const q4::gguf_tensor *gt = src256->file().tensor(gp + "ffn_gate_exps.weight");
                const q4::gguf_tensor *ut = src256->file().tensor(gp + "ffn_up_exps.weight");
                const q4::gguf_tensor *dt = src256->file().tensor(gp + "ffn_down_exps.weight");
                require(gt && ut && dt && gt->exl3 && ut->exl3 && dt->exl3,
                        "PR1 Pass2 test: located EXL3 expert tensors in src256");
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const auto &p1 = gt->exl3->pieces[e];
                    const auto &p3 = ut->exl3->pieces[e];
                    const auto &p2 = dt->exl3->pieces[e];
                    exp_ranges[il][e] = {
                        RangeKey{p1.trellis_part, p1.trellis_off, p1.trellis_bytes},
                        RangeKey{p3.trellis_part, p3.trellis_off, p3.trellis_bytes},
                        RangeKey{p2.trellis_part, p2.trellis_off, p2.trellis_bytes},
                    };
                }
            }

            auto run_pass2_case = [&](const char *label, bool repeatable, uint64_t ram_cap_bytes,
                                      uint64_t &stored_out, uint64_t &res_in_cold_out, uint64_t &res_total_out,
                                      uint64_t &static_in_cold_out, uint64_t &recent_in_cold_out) {
                CacheObs obs{};
                src256->mutable_file().set_exl3_cache_release_observer(&CacheObs::on_range, &CacheObs::on_all, &obs);
                struct ObsGuard {
                    q4::gguf_model_file *f = nullptr;
                    ~ObsGuard() noexcept {
                        if (f) f->set_exl3_cache_release_observer(nullptr, nullptr, nullptr);
                    }
                } clear_obs{&src256->mutable_file()};

                q4::gpu_backend_options gopt{};
                gopt.devices    = {0};
                gopt.repeatable = repeatable;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, repeatable);
                gm.set_cpu_ram_lane(true, 2);
                gm.set_expert_profile(prof_a_path.string());
                gm.set_ds4_exl3_vram_slots_cap(6u);  // 4 resident VRAM slots (2 static + 2 recent) + 2 stream slots
                if (ram_cap_bytes > 0ull) {
                    gm.set_ram_budget_cap(ram_cap_bytes);
                }
                gm.preload_weights();
                gm.prepopulate_ds4_exl3_expert_cache();

                const auto res_keys    = gm.ds4_exl3_resident_keys();
                const auto static_keys = gm.ds4_exl3_static_resident_keys();
                const auto recent_keys = gm.ds4_exl3_recent_resident_keys();
                res_total_out          = res_keys.size();
                stored_out             = gm.ds4_exl3_cold_store_experts();
                res_in_cold_out        = 0ull;
                static_in_cold_out     = 0ull;
                recent_in_cold_out     = 0ull;
                for (uint64_t k : static_keys) {
                    if (gm.ds4_exl3_cold_store_has_expert(static_cast<uint32_t>(k >> 32),
                                                          static_cast<uint32_t>(k & 0xffffffffu))) {
                        ++static_in_cold_out;
                        ++res_in_cold_out;
                    }
                }
                for (uint64_t k : recent_keys) {
                    if (gm.ds4_exl3_cold_store_has_expert(static_cast<uint32_t>(k >> 32),
                                                          static_cast<uint32_t>(k & 0xffffffffu))) {
                        ++recent_in_cold_out;
                        ++res_in_cold_out;
                    }
                }

                // Blanket release_all_exl3_caches() must NEVER be called!
                require(obs.all_calls == 0ull,
                        std::string("PR1 Pass2 [") + label + "] never calls blanket release_all_exl3_caches()");

                // Exact 1:1 check: every copied expert had all 3 ranges released, and ZERO uncopied
                // experts (including skipped statics) had release_exl3_range_cache() called on them!
                uint64_t expected_releases = 0ull;
                bool     exact_match       = true;
                for (uint32_t il = 0u; il < 2u; ++il) {
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const bool copied = gm.ds4_exl3_cold_store_has_expert(il, e);
                        if (copied) expected_releases += 3ull;
                        for (const RangeKey &rk : exp_ranges[il][e]) {
                            const size_t cnt = static_cast<size_t>(std::count(obs.ranges.begin(), obs.ranges.end(), rk));
                            if ((copied && cnt != 1u) || (!copied && cnt != 0u)) {
                                exact_match = false;
                            }
                        }
                    }
                }
                require(exact_match && obs.ranges.size() == expected_releases &&
                            stored_out * 3ull == expected_releases,
                        std::string("PR1 Pass2 [") + label + "] release_exl3_range_cache called ONLY on copied experts" +
                            " (stored=" + std::to_string(stored_out) + " releases=" +
                            std::to_string(obs.ranges.size()) + ")");
            };

            uint64_t stored = 0, res_in_cold = 0, res_total = 0, static_in_cold = 0, recent_in_cold = 0;

            // H1: !repeatable_ with ample budget -> Pass 1 (12 cold) + Pass 2 (2 evictable recent ONLY,
            // skipping 2 permanently pinned statics) populates 14/16 experts!
            run_pass2_case("non-repeatable ample budget", /*repeatable=*/false, 4ull << 20,
                           stored, res_in_cold, res_total, static_in_cold, recent_in_cold);
            require(res_total == 4ull && stored == 14ull && res_in_cold == 2ull &&
                        recent_in_cold == 2ull && static_in_cold == 0ull,
                    "PR1+PR2 Pass2 H1: !repeatable_ copies 12 cold + 2 recent and skips 2 pinned static experts"
                    " (stored=" + std::to_string(stored) + " recent_in_cold=" + std::to_string(recent_in_cold) +
                    " static_in_cold=" + std::to_string(static_in_cold) + ")");

            // H2: repeatable_ == true with ample budget -> Pass 2 skipped, only 12 cold experts populated,
            // 0 initially-VRAM experts copied or cache-released!
            run_pass2_case("repeatable ample budget", /*repeatable=*/true, 4ull << 20,
                           stored, res_in_cold, res_total, static_in_cold, recent_in_cold);
            require(res_total == 4ull && stored == 12ull && res_in_cold == 0ull && static_in_cold == 0ull,
                    "PR1 Pass2 H2: --repeatable skips Pass 2 (stored=" + std::to_string(stored) +
                        " res_in_cold=" + std::to_string(res_in_cold) + ")");

            // H3: !repeatable_ with tight budget exhausting mid-Pass-2 (512 KiB fits 12 cold ~460 KiB + 1 of 2 recent ~500 KiB < 512 KiB < 536 KiB).
            run_pass2_case("non-repeatable tight budget mid-Pass-2", /*repeatable=*/false, 512ull << 10,
                           stored, res_in_cold, res_total, static_in_cold, recent_in_cold);
            require(res_total == 4ull && stored > 12ull && stored < 14ull &&
                        res_in_cold == stored - 12ull && static_in_cold == 0ull,
                    "PR1+PR2 Pass2 H3: tight budget populates partial Pass 2 recent cleanly and skips statics"
                    " (stored=" + std::to_string(stored) + " res_in_cold=" + std::to_string(res_in_cold) + ")");

            // H4: !repeatable_ with tight budget exhausting mid-Pass-1 (~256 KiB < 460 KiB -> 0 VRAM experts).
            run_pass2_case("non-repeatable tight budget mid-Pass-1", /*repeatable=*/false, 256ull << 10,
                           stored, res_in_cold, res_total, static_in_cold, recent_in_cold);
            require(res_total == 4ull && stored > 0ull && stored < 12ull &&
                        res_in_cold == 0ull && static_in_cold == 0ull,
                    "PR1 Pass2 H4: budget exhausted in Pass 1 skips Pass 2 and keeps uncopied cache intact"
                    " (stored=" + std::to_string(stored) + " res_in_cold=" + std::to_string(res_in_cold) + ")");
        }

        // ---------------------------------------------------------------------
        // Part I (Live CPU-EMU RC3 + Pass-2 static-skip verification):
        //   - I-Live-1: Mixed 4-bpw (L0, k2=8) vs 3-bpw (L1, k2=6) per-layer slot byte sizing +
        //     auto-discovered 4-row raw profile in <model>/maya-ds4/expert-profile.bin -> L1 gets
        //     strictly smaller slot_bytes and strictly more VRAM slots at identical share!
        //   - I-Live-2: Per-layer (statics, recent) isolation, decode hysteresis (>=2 hits in 8 steps,
        //     <=2 fills/layer/step, age-out after 8 steps), warmup T<64 no-promo, prompt T>=64 M>=4
        //     recent-only promo, dispatch_epoch reservation anti-aliasing, --repeatable freeze, and
        //     Pass-2 copying evictable `recent` while skipping permanently pinned `static` residents.
        // ---------------------------------------------------------------------
        {
            // I-Live-1: Live mixed-bpw (L0=4-bpw, L1=3-bpw) + <model>/maya-ds4/expert-profile.bin (4 rows for 2 trunk layers).
            const std::filesystem::path mix_dir =
                std::filesystem::temp_directory_path() /
                ("maya_p6_rc3_mixbpw_" + std::to_string(reinterpret_cast<uintptr_t>(&e_devs)));
            std::filesystem::remove_all(mix_dir, ec);
            const std::vector<uint32_t> k2_mix = {8u, 6u};  // L0: 4-bpw, L1: 3-bpw
            build_tiny_ds4_exl3_dir(mix_dir, /*nl=*/2u, /*ne=*/8u, /*ff=*/256u, &k2_mix);
            CleanupGuard cleanup_mix{mix_dir};

            // Place a 4-layer (2 trunk + 2 MTP) raw binary profile in <model>/maya-ds4/expert-profile.bin
            // with IDENTICAL smooth distributions on L0 & L1 so per-byte `share / unit_bytes` favors L1 (3-bpw).
            std::filesystem::create_directories(mix_dir / "maya-ds4");
            {
                const uint32_t row[8] = {2000u, 1800u, 1600u, 1400u, 1200u, 1000u, 800u, 600u};
                std::vector<uint32_t> raw4(4u * 8u, 99999u);
                for (uint32_t il = 0u; il < 2u; ++il) {
                    for (uint32_t e = 0u; e < 8u; ++e) raw4[il * 8u + e] = row[e];
                }
                std::ofstream pf(mix_dir / "maya-ds4" / "expert-profile.bin", std::ios::binary | std::ios::trunc);
                pf.write(reinterpret_cast<const char *>(raw4.data()),
                         static_cast<std::streamsize>(raw4.size() * sizeof(uint32_t)));
            }

            ScopedEnv e_p1("MAYA_Q4_EXPERT_PROFILE", nullptr);
            ScopedEnv e_p2("MAYA_DS4_EXPERT_PROFILE", nullptr);
            ScopedEnv e_rst("MAYA_PROFILE_RESET", nullptr);
            auto src_mix    = maya::loader::gguf_source::open(mix_dir.string());
            auto mfiles_mix = maya::loader::make_model_files(*src_mix);
            auto inst_mix   = maya::loader::create(mod, nullptr, &mfiles_mix->files);
            auto geom_mix   = maya::loader::read_geometry(*src_mix);
            auto binder_mix = std::make_unique<maya::loader::role_binder>(*src_mix, mfiles_mix->files.n_layer);
            require(binder_mix->bind(mod, inst_mix.get(), geom_mix) == 0,
                    "Part I-Live-1: mixed-bpw binder.bind succeeded");

            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = false;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            maya::e2e::gpu_model gm(mod, inst_mix.get(), *src_mix, *binder_mix, 2u, geom_mix, ops, 0, false);
            gm.set_cpu_ram_lane(true, 2);
            gm.set_ds4_exl3_vram_slots_cap(8u);  // 6 resident + 2 stream
            gm.preload_weights();
            gm.prepopulate_ds4_exl3_expert_cache();

            const size_t sb0   = gm.ds4_exl3_layer_slot_bytes(0u);
            const size_t sb1   = gm.ds4_exl3_layer_slot_bytes(1u);
            const uint32_t ns0 = gm.ds4_exl3_layer_vram_slots(0u);
            const uint32_t ns1 = gm.ds4_exl3_layer_vram_slots(1u);
            const uint32_t t0  = 0u;
            const auto lg_mix  = gm.forward(&t0, 1u);
            const auto keys    = gm.ds4_exl3_resident_keys();
            require(sb1 > 0u && sb1 < sb0 && ns0 + ns1 == 6u && ns1 > ns0 &&
                        keys.size() == 6u && !lg_mix.empty() && std::isfinite(lg_mix[0]),
                    "Part I-Live-1: 3-bpw L1 has strictly smaller slot_bytes (" + std::to_string(sb1) + " < " +
                        std::to_string(sb0) + ") and strictly more VRAM slots (" + std::to_string(ns1) + " > " +
                        std::to_string(ns0) + ") via auto-discovered 4-row maya-ds4/expert-profile.bin");
        }

        {
            // I-Live-2: Per-layer (statics, recent) isolation, decode hysteresis (2-of-8, <=2/layer/step),
            // warmup T<64 no-promo, prompt T>=64 M>=4 recent-only promo, dispatch_epoch reservation,
            // --repeatable 100% freeze, and Pass-2 static-skip vs recent-copy.
            const std::filesystem::path prof_iso_path = tmp_dir_256 / "expert-profile-iso.bin";
            {
                const uint32_t row[8] = {10000u, 8000u, 6000u, 4000u, 1u, 1u, 1u, 1u};
                std::vector<uint32_t> raw(16u, 1u);
                for (uint32_t il = 0u; il < 2u; ++il) {
                    for (uint32_t e = 0u; e < 8u; ++e) raw[il * 8u + e] = row[e];
                }
                std::ofstream pf(prof_iso_path, std::ios::binary | std::ios::trunc);
                pf.write(reinterpret_cast<const char *>(raw.data()),
                         static_cast<std::streamsize>(raw.size() * sizeof(uint32_t)));
            }
            auto key_of = [](uint32_t il, uint32_t e) -> uint64_t {
                return (static_cast<uint64_t>(il) << 32) | static_cast<uint64_t>(e);
            };
            auto filter_layer = [](const std::vector<uint64_t> &keys, uint32_t il) {
                std::vector<uint64_t> out;
                for (uint64_t k : keys) {
                    if (static_cast<uint32_t>(k >> 32) == il) out.push_back(k);
                }
                return out;
            };

            // (a) Non-repeatable decode hysteresis (WIN=8, NEED=2, FILLS=1, STEP_CAP=8) + tiny verify window +
            //     T>=16 end-of-prefill warmup (default OFF, explicit opt-in ON) + Pass-2 static skip.
            {
                ScopedEnv e_noborrow("MAYA_DS4_TP_BORROW", "0");
                ScopedEnv e_eager("MAYA_DS4_EXL3_EAGER_COLD", "1");
                ScopedEnv e_numa("MAYA_DS4_EXL3_NUMA_COPY", "1");
                ScopedEnv e_rc1("MAYA_DS4_RECENT", nullptr);
                ScopedEnv e_rc2("DS4_RECENT", nullptr);
                ScopedEnv e_w1("MAYA_DS4_RECENT_WIN", nullptr);
                ScopedEnv e_w2("DS4_RECENT_WIN", nullptr);
                ScopedEnv e_n1("MAYA_DS4_RECENT_NEED", nullptr);
                ScopedEnv e_n2("DS4_RECENT_NEED", nullptr);
                ScopedEnv e_f1("MAYA_DS4_RECENT_FILLS", nullptr);
                ScopedEnv e_f2("DS4_RECENT_FILLS", nullptr);
                ScopedEnv e_s1("MAYA_DS4_RECENT_STEP_CAP", nullptr);
                ScopedEnv e_s2("DS4_RECENT_STEP_CAP", nullptr);
                ScopedEnv e_pw1("MAYA_DS4_PREFILL_WARM_RECENT", nullptr);
                ScopedEnv e_pw2("DS4_PREFILL_WARM_RECENT", nullptr);
                ScopedEnv e_p1("MAYA_DS4_RECENT_PRESEED", nullptr);
                ScopedEnv e_p2("DS4_RECENT_PRESEED", nullptr);
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0};
                gopt.repeatable = false;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                gm.set_cpu_ram_lane(true, 2);
                gm.set_expert_profile(prof_iso_path.string());
                gm.set_ds4_exl3_vram_slots_cap(10u);  // 8 res + 2 stream -> L0: 2s+2r, L1: 2s+2r
                gm.set_ram_budget_cap(4ull << 20);
                gm.preload_weights();
                gm.prepopulate_ds4_exl3_expert_cache();

                const auto statics_init = gm.ds4_exl3_static_resident_keys();
                const auto recents_init = gm.ds4_exl3_recent_resident_keys();
                const auto l0_stat_init = filter_layer(statics_init, 0u);
                const auto l0_rec_init  = filter_layer(recents_init, 0u);
                const auto l1_stat_init = filter_layer(statics_init, 1u);
                require(gm.ds4_exl3_layer_static_slots(0u) == 2u && gm.ds4_exl3_layer_recent_slots(0u) == 2u &&
                            gm.ds4_exl3_layer_static_slots(1u) == 2u && gm.ds4_exl3_layer_recent_slots(1u) == 2u &&
                            l0_stat_init == std::vector<uint64_t>({key_of(0u, 0u), key_of(0u, 1u)}) &&
                            l0_rec_init == std::vector<uint64_t>({key_of(0u, 2u), key_of(0u, 3u)}),
                        "Part I-Live-2: exact initial per-layer (2 static + 2 pre-seeded recent) partition");

                // Pass-2 static skip: 8 cold + 4 recent copied (12/16), ALL 4 statics skipped!
                bool pass2_split_ok = (gm.ds4_exl3_cold_store_experts() == 12ull);
                for (uint64_t k : statics_init) {
                    if (gm.ds4_exl3_cold_store_has_expert(static_cast<uint32_t>(k >> 32),
                                                          static_cast<uint32_t>(k & 0xffffffffu))) {
                        pass2_split_ok = false;
                    }
                }
                for (uint64_t k : recents_init) {
                    if (!gm.ds4_exl3_cold_store_has_expert(static_cast<uint32_t>(k >> 32),
                                                           static_cast<uint32_t>(k & 0xffffffffu))) {
                        pass2_split_ok = false;
                    }
                }
                require(pass2_split_ok,
                        "Part I-Live-2: Pass 2 copies all 4 evictable recent residents and skips all 4 pinned statics");

                // 1st cold decode miss (tok=3 -> L0 cold {4, 5}): < NEED=2 hits in 8 steps -> NO promotion!
                const uint32_t tok_hit  = 0u;  // L0 static {0, 1}
                const uint32_t tok_45   = 3u;  // L0 cold {4, 5}
                const uint32_t tok_67   = 4u;  // L0 cold {6, 7}
                (void) gm.forward(&tok_45, 1u);
                require(filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u) == l0_rec_init &&
                            gm.ds4_exl3_static_resident_keys() == statics_init,
                        "Part I-Live-2: single cold decode hit (1/8 < NEED=2) does NOT promote into recent or evict statics");

                // 8 all-hit decode steps age the prior miss out of L0's 8-step sliding window!
                for (int s = 0; s < 8; ++s) (void) gm.forward(&tok_hit, 1u);
                (void) gm.forward(&tok_45, 1u);
                require(filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u) == l0_rec_init &&
                            gm.ds4_exl3_static_resident_keys() == statics_init,
                        "Part I-Live-2: cold miss after 8-step age-out still has only 1 hit in window (no promotion)");

                // 2nd cold decode miss within 8 steps -> promotes ONLY 1 expert (FILLS=1 -> {4}, ascending id),
                // leaving all statics and L1 statics 100% untouched!
                (void) gm.forward(&tok_45, 1u);
                const auto l0_rec_after_2nd = filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u);
                const bool has_4_only =
                    std::find(l0_rec_after_2nd.begin(), l0_rec_after_2nd.end(), key_of(0u, 4u)) != l0_rec_after_2nd.end() &&
                    std::find(l0_rec_after_2nd.begin(), l0_rec_after_2nd.end(), key_of(0u, 5u)) == l0_rec_after_2nd.end();
                require(has_4_only && gm.ds4_exl3_static_resident_keys() == statics_init &&
                            filter_layer(gm.ds4_exl3_static_resident_keys(), 1u) == l1_stat_init,
                        "Part I-Live-2: 2nd cold hit within 8 decode steps promotes 1 expert {4} (FILLS=1, statics untouched)");

                // 3rd cold decode miss -> expert 4 hits VRAM, expert 5 (3/8 hits) promotes into L0 recent -> {4, 5}!
                (void) gm.forward(&tok_45, 1u);
                const auto l0_rec_after_dec = filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u);
                require(l0_rec_after_dec == std::vector<uint64_t>({key_of(0u, 4u), key_of(0u, 5u)}) &&
                            gm.ds4_exl3_static_resident_keys() == statics_init &&
                            filter_layer(gm.ds4_exl3_static_resident_keys(), 1u) == l1_stat_init &&
                            gm.ds4_exl3_resident_keys().size() == 8u,
                        "Part I-Live-2: 3rd decode step promotes remaining cold expert {5} so L0 recent={4,5} (statics untouched)");

                // Tiny verify window (T=8 < 16) routing L0 cold {6, 7} (M=8 >= 4): MUST NOT promote!
                std::vector<uint32_t> tiny8(8u, tok_67);
                (void) gm.forward(tiny8.data(), static_cast<uint32_t>(tiny8.size()));
                require(filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u) == l0_rec_after_dec &&
                            gm.ds4_exl3_static_resident_keys() == statics_init,
                        "Part I-Live-2: tiny multi-token step (T=8 < 16) triggers 0 promotions and leaves statics/recent intact");

                // Batch prefill (T=16 >= 16) under DEFAULT (MAYA_DS4_PREFILL_WARM_RECENT=0): 0 promotions!
                std::vector<uint32_t> prompt16(16u, tok_67);
                (void) gm.forward(prompt16.data(), static_cast<uint32_t>(prompt16.size()));
                require(filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u) == l0_rec_after_dec &&
                            gm.ds4_exl3_static_resident_keys() == statics_init,
                        "Part I-Live-2: T=16 prefill triggers 0 promotions by default (PREFILL_WARM=0)");

                // Explicit opt-in MAYA_DS4_PREFILL_WARM_RECENT=8: T=16 prefill warms M>=4 expert into
                // L0 recent ONLY, capped at min(n_recent/2, 8) == 1 (expert 6, ascending id), statics untouched!
                {
                    ScopedEnv e_pw_optin("MAYA_DS4_PREFILL_WARM_RECENT", "8");
                    (void) gm.forward(prompt16.data(), static_cast<uint32_t>(prompt16.size()));
                }
                const auto l0_rec_after_pf = filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u);
                const bool has_6           = std::find(l0_rec_after_pf.begin(), l0_rec_after_pf.end(), key_of(0u, 6u)) !=
                                             l0_rec_after_pf.end();
                const bool has_7           = std::find(l0_rec_after_pf.begin(), l0_rec_after_pf.end(), key_of(0u, 7u)) !=
                                             l0_rec_after_pf.end();
                require(has_6 && !has_7 && gm.ds4_exl3_static_resident_keys() == statics_init &&
                            gm.ds4_exl3_resident_keys().size() == 8u,
                        "Part I-Live-2: opt-in T=16 prefill warms M>=4 expert capped at min(n_recent/2, 8)=1 with 0 static evictions");
            }

            // (b) dispatch_epoch reservation check: all recent slots reserved on current token -> zero aliasing!
            {
                ScopedEnv e_rc1("MAYA_DS4_RECENT", nullptr);
                ScopedEnv e_rc2("DS4_RECENT", nullptr);
                ScopedEnv e_w1("MAYA_DS4_RECENT_WIN", nullptr);
                ScopedEnv e_w2("DS4_RECENT_WIN", nullptr);
                ScopedEnv e_n1("MAYA_DS4_RECENT_NEED", nullptr);
                ScopedEnv e_n2("DS4_RECENT_NEED", nullptr);
                ScopedEnv e_f1("MAYA_DS4_RECENT_FILLS", nullptr);
                ScopedEnv e_f2("DS4_RECENT_FILLS", nullptr);
                ScopedEnv e_s1("MAYA_DS4_RECENT_STEP_CAP", nullptr);
                ScopedEnv e_s2("DS4_RECENT_STEP_CAP", nullptr);
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0};
                gopt.repeatable = false;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                gm.set_cpu_ram_lane(true, 2);
                gm.set_expert_profile(prof_a_path.string());
                gm.set_ds4_exl3_vram_slots_cap(4u);  // 2 res + 2 stream -> L0: 1 static {0} + 1 recent {2}
                gm.preload_weights();
                gm.prepopulate_ds4_exl3_expert_cache();

                require(gm.ds4_exl3_static_resident_keys() == std::vector<uint64_t>({key_of(0u, 0u)}) &&
                            gm.ds4_exl3_recent_resident_keys() == std::vector<uint64_t>({key_of(0u, 2u)}),
                        "Part I-Live-2b: cap=4 initializes L0 to 1 static {0} + 1 recent {2}");
                // tok=1 routes {1, 2}: 2 hits the ONLY recent slot (reserved by dispatch_epoch), so even on
                // the 2nd hit (== NEED=2) of cold expert 1, recent slot {2} MUST NOT be evicted mid-token!
                const uint32_t tok_12 = 1u;
                const uint32_t tok_01 = 0u;
                (void) gm.forward(&tok_12, 1u);
                (void) gm.forward(&tok_12, 1u);
                require(gm.ds4_exl3_recent_resident_keys() == std::vector<uint64_t>({key_of(0u, 2u)}) &&
                            gm.ds4_exl3_static_resident_keys() == std::vector<uint64_t>({key_of(0u, 0u)}),
                        "Part I-Live-2b: dispatch_epoch reservation prevents evicting an active recent slot on same token");
                // tok=0 routes {0, 1}: 2 is no longer routed (unreserved), so cold expert 1 (3 hits in window)
                // cleanly promotes into the recent slot while static {0} stays pinned!
                (void) gm.forward(&tok_01, 1u);
                require(gm.ds4_exl3_recent_resident_keys() == std::vector<uint64_t>({key_of(0u, 1u)}) &&
                            gm.ds4_exl3_static_resident_keys() == std::vector<uint64_t>({key_of(0u, 0u)}),
                        "Part I-Live-2b: cold expert promotes once recent slot is unreserved, leaving static pinned");
            }

            // (c) --repeatable mode freezes 100% of slots (n_recent == 0, 0 promotions across decode & prompt).
            {
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0};
                gopt.repeatable = true;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, true);
                gm.set_cpu_ram_lane(true, 2);
                gm.set_expert_profile(prof_iso_path.string());
                gm.set_ds4_exl3_vram_slots_cap(10u);
                gm.preload_weights();
                gm.prepopulate_ds4_exl3_expert_cache();

                const auto keys_before = gm.ds4_exl3_resident_keys();
                const uint32_t tok_45  = 3u;
                for (int s = 0; s < 4; ++s) (void) gm.forward(&tok_45, 1u);
                std::vector<uint32_t> p64(64u, 4u);
                (void) gm.forward(p64.data(), static_cast<uint32_t>(p64.size()));
                require(gm.ds4_exl3_layer_recent_slots(0u) == 0u && gm.ds4_exl3_layer_recent_slots(1u) == 0u &&
                            gm.ds4_exl3_exp_promotions() == 0ull && gm.ds4_exl3_resident_keys() == keys_before,
                        "Part I-Live-2c: --repeatable keeps 100% static frozen slots with 0 promotions across decode & prompt");
            }

            // (d) 2-stage async DS4_RECENT promotions (MAYA_DS4_ASYNC_PROMO=1) under tuned defaults
            //     (WIN=8, NEED=2, FILLS=1, STEP_CAP=8): runs cold on CPU on promo step (0 stall in prepare),
            //     polls & commits via Stage A + Stage B on next tokens to hit VRAM, and drains cleanly on reset().
            {
                ScopedEnv e_ap("MAYA_DS4_ASYNC_PROMO", "1");
                ScopedEnv e_noborrow("MAYA_DS4_TP_BORROW", "0");
                ScopedEnv e_rc1("MAYA_DS4_RECENT", nullptr);
                ScopedEnv e_rc2("DS4_RECENT", nullptr);
                ScopedEnv e_w1("MAYA_DS4_RECENT_WIN", nullptr);
                ScopedEnv e_w2("DS4_RECENT_WIN", nullptr);
                ScopedEnv e_n1("MAYA_DS4_RECENT_NEED", nullptr);
                ScopedEnv e_n2("DS4_RECENT_NEED", nullptr);
                ScopedEnv e_f1("MAYA_DS4_RECENT_FILLS", nullptr);
                ScopedEnv e_f2("DS4_RECENT_FILLS", nullptr);
                ScopedEnv e_s1("MAYA_DS4_RECENT_STEP_CAP", nullptr);
                ScopedEnv e_s2("DS4_RECENT_STEP_CAP", nullptr);
                ScopedEnv e_p1("MAYA_DS4_RECENT_PRESEED", nullptr);
                ScopedEnv e_p2("DS4_RECENT_PRESEED", nullptr);
                q4::gpu_backend_options gopt{};
                gopt.devices    = {0};
                gopt.repeatable = false;
                Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                gm.set_cpu_ram_lane(true, 2);
                gm.set_expert_profile(prof_iso_path.string());
                gm.set_ds4_exl3_vram_slots_cap(10u);  // L0: 2 static {0,1} + 2 recent {2,3}
                gm.set_ram_budget_cap(4ull << 20);
                gm.preload_weights();
                gm.prepopulate_ds4_exl3_expert_cache();

                const auto statics_init = gm.ds4_exl3_static_resident_keys();
                const uint32_t tok_hit  = 0u;  // L0 static {0,1}
                const uint32_t tok_45   = 3u;  // L0 cold {4,5}
                const uint32_t tok_67   = 4u;  // L0 cold {6,7}

                // Miss #1: 1/8 (< NEED=2) -> no promo, runs on CPU.
                (void) gm.forward(&tok_45, 1u);
                const uint64_t promos_before_2nd = gm.ds4_exl3_exp_promotions();
                const uint64_t cpu_before_p      = gm.stats().ds4_exl3_exp_cpu_evals;
                // Miss #2: 2/8 -> runs {4,5} on CPU THIS token (0 sync upload in prepare!) and enqueues 1 async promo (FILLS=1 -> {4})!
                (void) gm.forward(&tok_45, 1u);
                const uint64_t cpu_after_p = gm.stats().ds4_exl3_exp_cpu_evals;
                require((gm.ds4_exl3_exp_promotions() - promos_before_2nd) >= 1ull &&
                            (cpu_after_p - cpu_before_p) >= 2ull,
                        "Part I-Live-2d: async promo runs cold experts on CPU this token and enqueues background fill");

                // Poll naturally across subsequent decode steps (without calling resident_keys() drain!) until ready.
                for (int w = 0; w < 50 && gm.ds4_exl3_async_promo_in_flight() > 0u; ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    (void) gm.forward(&tok_hit, 1u);
                }
                require(gm.ds4_exl3_async_promo_in_flight() == 0u,
                        "Part I-Live-2d: Stage A + Stage B async promo must commit cleanly via non-blocking poll");

                // Miss #3: committed expert {4} hits VRAM while cold expert {5} (3/8) enqueues 2nd async promo!
                const uint64_t hits_before = gm.stats().ds4_exl3_exp_vram_hits;
                (void) gm.forward(&tok_45, 1u);
                const uint64_t hits_after = gm.stats().ds4_exl3_exp_vram_hits;
                require((hits_after - hits_before) >= 1ull,
                        "Part I-Live-2d: committed async-promoted expert {4} hits VRAM on next decode");

                for (int w = 0; w < 50 && gm.ds4_exl3_async_promo_in_flight() > 0u; ++w) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    (void) gm.forward(&tok_hit, 1u);
                }
                require(gm.ds4_exl3_async_promo_in_flight() == 0u,
                        "Part I-Live-2d: 2nd async promo commits cleanly via non-blocking poll");

                // Subsequent decode of tok_45 hits BOTH {4,5} in VRAM!
                const uint64_t hits_before2 = gm.stats().ds4_exl3_exp_vram_hits;
                (void) gm.forward(&tok_45, 1u);
                const uint64_t hits_after2 = gm.stats().ds4_exl3_exp_vram_hits;
                require((hits_after2 - hits_before2) >= 2ull &&
                            gm.ds4_exl3_static_resident_keys() == statics_init,
                        "Part I-Live-2d: committed async-promoted experts {4,5} must hit VRAM on subsequent decode");

                // Trigger another async promo ({6,7}) and immediately reset() -> clean drain with 0 in-flight & 0 leaks.
                (void) gm.forward(&tok_67, 1u);
                (void) gm.forward(&tok_67, 1u);
                gm.reset();
                require(gm.ds4_exl3_async_promo_in_flight() == 0u &&
                            gm.ds4_exl3_static_resident_keys() == statics_init,
                        "Part I-Live-2d: reset() must drain in-flight async promos cleanly without evicting statics");
            }

            // (e) Global per-token DS4_RECENT_STEP_CAP enforcement + clean reset on next token
            //     (verifies BOTH single-GPU emit_ds4_step and 2-rank TP ds4_tp_begin_step, plus
            //     preserving cold hit history on capped steps and unlimited STEP_CAP=0 control).
            {
                ScopedEnv e_ap("MAYA_DS4_ASYNC_PROMO", "0");
                ScopedEnv e_noborrow("MAYA_DS4_TP_BORROW", "0");
                ScopedEnv e_rc1("MAYA_DS4_RECENT", nullptr);
                ScopedEnv e_rc2("DS4_RECENT", nullptr);
                ScopedEnv e_w1("MAYA_DS4_RECENT_WIN", "8");
                ScopedEnv e_w2("DS4_RECENT_WIN", nullptr);
                ScopedEnv e_n1("MAYA_DS4_RECENT_NEED", "2");
                ScopedEnv e_n2("DS4_RECENT_NEED", nullptr);
                ScopedEnv e_f1("MAYA_DS4_RECENT_FILLS", "2");
                ScopedEnv e_f2("DS4_RECENT_FILLS", nullptr);
                ScopedEnv e_p1("MAYA_DS4_RECENT_PRESEED", nullptr);
                ScopedEnv e_p2("DS4_RECENT_PRESEED", nullptr);
                const uint32_t tok_45 = 3u;  // L0 cold {4, 5}

                // Single-GPU: STEP_CAP=1 caps a token that would otherwise promote >=2 (FILLS=2),
                // then resets cleanly on the next token so expert 5 immediately promotes!
                {
                    ScopedEnv e_sc1("MAYA_DS4_RECENT_STEP_CAP", "1");
                    ScopedEnv e_sc2("DS4_RECENT_STEP_CAP", nullptr);
                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                    gm.set_cpu_ram_lane(true, 2);
                    gm.set_expert_profile(prof_iso_path.string());
                    gm.set_ds4_exl3_vram_slots_cap(10u);  // L0: 2s+2r, L1: 2s+2r
                    gm.preload_weights();
                    gm.prepopulate_ds4_exl3_expert_cache();

                    (void) gm.forward(&tok_45, 1u);
                    const uint64_t p1 = gm.ds4_exl3_exp_promotions();
                    (void) gm.forward(&tok_45, 1u);
                    const uint64_t p2 = gm.ds4_exl3_exp_promotions();
                    (void) gm.forward(&tok_45, 1u);
                    const uint64_t p3 = gm.ds4_exl3_exp_promotions();
                    require(p1 == 0ull && p2 == 1ull && p3 == 2ull,
                            "Part I-Live-2e: single-GPU STEP_CAP=1 bounds decode promos to <=1/tok across layers "
                            "and resets cleanly on next token (p1=" + std::to_string(p1) +
                            " p2=" + std::to_string(p2) + " p3=" + std::to_string(p3) + ")");
                }

                // Single-GPU control: STEP_CAP=0 disables global cap so step 2 promotes >=2 experts!
                {
                    ScopedEnv e_sc1("MAYA_DS4_RECENT_STEP_CAP", "0");
                    ScopedEnv e_sc2("DS4_RECENT_STEP_CAP", nullptr);
                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                    gm.set_cpu_ram_lane(true, 2);
                    gm.set_expert_profile(prof_iso_path.string());
                    gm.set_ds4_exl3_vram_slots_cap(10u);
                    gm.preload_weights();
                    gm.prepopulate_ds4_exl3_expert_cache();

                    (void) gm.forward(&tok_45, 1u);
                    (void) gm.forward(&tok_45, 1u);
                    require(gm.ds4_exl3_exp_promotions() >= 2ull,
                            "Part I-Live-2e: STEP_CAP=0 unlimited control promotes >=2 experts in one decode step");
                }

                // 2-rank TP: ds4_tp_begin_step resets ds4_recent_step_promos_ cleanly on every T=1 token.
                {
                    ScopedEnv e_sc1("MAYA_DS4_RECENT_STEP_CAP", "1");
                    ScopedEnv e_sc2("DS4_RECENT_STEP_CAP", nullptr);
                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0, 1};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 0, false);
                    auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 1, false);
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                        mr->set_cpu_ram_lane(true, 2);
                        mr->set_expert_profile(prof_iso_path.string());
                        mr->set_ds4_exl3_vram_slots_cap(10u);
                        maya::e2e::gpu_model::tp_rank_config rcfg{};
                        rcfg.tp_degree                = 2u;
                        rcfg.tp_rank                  = r;
                        rcfg.tp_devices               = {0, 1};
                        rcfg.homogeneous              = true;
                        rcfg.replicate_shared_experts = true;
                        mr->configure_tp(rcfg);
                        mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
                    }
                    maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/false, 4096u);
                    maya::e2e::ds4_tp_stage_exec st{};
                    st.ranks       = {m0.get(), m1.get()};
                    st.devs        = {0, 1};
                    st.layer_begin = 0u;
                    st.layer_end   = 2u;
                    st.holds_head  = true;
                    st.comm        = &comm;

                    std::vector<float> lg;
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_45, 1u, false, false, true, nullptr, &lg);
                    const uint64_t r0_p1 = m0->ds4_exl3_exp_promotions();
                    const uint64_t r1_p1 = m1->ds4_exl3_exp_promotions();
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_45, 1u, false, false, true, nullptr, &lg);
                    const uint64_t r0_p2 = m0->ds4_exl3_exp_promotions();
                    const uint64_t r1_p2 = m1->ds4_exl3_exp_promotions();
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_45, 1u, false, false, true, nullptr, &lg);
                    const uint64_t r0_p3 = m0->ds4_exl3_exp_promotions();
                    const uint64_t r1_p3 = m1->ds4_exl3_exp_promotions();
                    require(r0_p1 == 0ull && r1_p1 == 0ull &&
                                r0_p2 == 1ull && r1_p2 == 1ull &&
                                r0_p3 == 2ull && r1_p3 == 2ull,
                            "Part I-Live-2e: 2-rank TP STEP_CAP=1 caps each rank to <=1 promo/tok and resets in ds4_tp_begin_step");
                }
            }

            // (f) Live 2-rank Fused Single-Barrier T=1 FFN Consensus vs 2-phase consensus on mixed &
            //     asymmetric GPU/CPU residency (Rank 0 has {0,2}, Rank 1 has {2,4}: expert 2 agrees GPU,
            //     expert 0 on Rank 0 ONLY is forced cleanly to CPU fallback), plus live exception throw
            //     on Rank 1 and Rank 0 proving ZERO deadlock.
            {
                ScopedEnv e_rc1("MAYA_DS4_RECENT", "0");
                ScopedEnv e_rc2("DS4_RECENT", nullptr);
                ScopedEnv e_lp("MAYA_DS4_MOE_LATE_PART", "1");
                const uint32_t tok_bc = 1u;  // L0 routes {1, 2}: 2 resident on BOTH -> GPU; 1 cold -> CPU
                const uint32_t tok_ab = 0u;  // L0 routes {0, 1}: 0 resident on R0 ONLY -> forced CPU fallback!
                const std::vector<uint32_t> seq = {tok_bc, tok_ab, tok_bc, tok_ab};

                // Solo FP32 reference for the 4-token sequence.
                std::vector<std::vector<float>> solo_ref_lgs;
                {
                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                    gm.set_cpu_ram_lane(true, 2);
                    gm.set_expert_profile(prof_a_path.string());
                    gm.set_ds4_exl3_vram_slots_cap(18u);
                    gm.preload_weights();
                    gm.prepopulate_ds4_exl3_expert_cache();
                    for (uint32_t tok : seq) solo_ref_lgs.push_back(gm.forward(&tok, 1u));
                }

                struct FusedTpRun {
                    std::vector<std::vector<float>> logits;
                    std::vector<uint64_t>           cpu_deltas;
                };
                auto run_2rank_consensus = [&](bool fused) -> FusedTpRun {
                    ScopedEnv e_fused("MAYA_DS4_FUSED_T1_FFN", fused ? "1" : "0");
                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0, 1};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 0, false);
                    auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 1, false);
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                        mr->set_cpu_ram_lane(true, 2);
                        mr->set_expert_profile(r == 0u ? prof_a_path.string() : prof_c_path.string());
                        mr->set_ds4_exl3_vram_slots_cap(4u);  // 2 resident static slots: R0={0,2}, R1={2,4}
                        maya::e2e::gpu_model::tp_rank_config rcfg{};
                        rcfg.tp_degree                = 2u;
                        rcfg.tp_rank                  = r;
                        rcfg.tp_devices               = {0, 1};
                        rcfg.homogeneous              = true;
                        rcfg.replicate_shared_experts = true;
                        mr->configure_tp(rcfg);
                        mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
                    }
                    maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/false, 4096u);
                    maya::e2e::ds4_tp_stage_exec st{};
                    st.ranks       = {m0.get(), m1.get()};
                    st.devs        = {0, 1};
                    st.layer_begin = 0u;
                    st.layer_end   = 2u;
                    st.holds_head  = true;
                    st.comm        = &comm;

                    FusedTpRun out{};
                    for (uint32_t tok : seq) {
                        const uint64_t cpu_before = m0->stats().ds4_exl3_exp_cpu_evals;
                        std::vector<float> lg;
                        maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok, 1u, false, false, true, nullptr, &lg);
                        out.cpu_deltas.push_back(m0->stats().ds4_exl3_exp_cpu_evals - cpu_before);
                        out.logits.push_back(std::move(lg));
                    }
                    return out;
                };

                const FusedTpRun res_2phase = run_2rank_consensus(/*fused=*/false);
                const FusedTpRun res_fused  = run_2rank_consensus(/*fused=*/true);
                bool parity_ok = (res_2phase.logits.size() == seq.size() && res_fused.logits.size() == seq.size());
                float max_d_fused_2p = 0.0f;
                double min_cos_solo  = 1.0;
                for (size_t i = 0u; i < seq.size() && parity_ok; ++i) {
                    const float d = max_abs_diff(res_2phase.logits[i].data(), res_fused.logits[i].data(),
                                                 res_fused.logits[i].size());
                    if (d > max_d_fused_2p) max_d_fused_2p = d;
                    const double cs = cosine_sim(solo_ref_lgs[i].data(), res_fused.logits[i].data(),
                                                 res_fused.logits[i].size());
                    if (cs < min_cos_solo) min_cos_solo = cs;
                    if (res_2phase.cpu_deltas[i] != res_fused.cpu_deltas[i]) parity_ok = false;
                }
                // tok_bc: L0 expert 2 runs GPU on both ranks, expert 1 + 2 L1 experts on CPU => delta == 3.
                // tok_ab: L0 expert 0 resident ONLY on R0 -> forced CPU fallback + expert 1 + 2 L1 => delta == 4!
                require(parity_ok && max_d_fused_2p < 1e-5f && min_cos_solo > 0.995 &&
                            res_fused.cpu_deltas[0] == 3ull && res_fused.cpu_deltas[1] == 4ull &&
                            res_fused.cpu_deltas[2] == 3ull && res_fused.cpu_deltas[3] == 4ull,
                        "Part I-Live-2f: fused single-barrier T=1 FFN matches 2-phase consensus on mixed GPU/CPU & "
                        "asymmetric Rank-0-only residency (max_diff=" + std::to_string(max_d_fused_2p) +
                        " min_cos_solo=" + std::to_string(min_cos_solo) +
                        " cpu_deltas=[" + std::to_string(res_fused.cpu_deltas[0]) + "," +
                        std::to_string(res_fused.cpu_deltas[1]) + "])");

                // Live exception safety: throw on Rank 1 and Rank 0 inside fused single-barrier FFN -> ZERO deadlock!
                for (int fail_dev : {1, 0}) {
                    ScopedEnv e_fused("MAYA_DS4_FUSED_T1_FFN", "1");
                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0, 1};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 0, false);
                    auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 1, false);
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                        mr->set_cpu_ram_lane(true, 2);
                        mr->set_expert_profile(prof_a_path.string());
                        mr->set_ds4_exl3_vram_slots_cap(4u);
                        maya::e2e::gpu_model::tp_rank_config rcfg{};
                        rcfg.tp_degree                = 2u;
                        rcfg.tp_rank                  = r;
                        rcfg.tp_devices               = {0, 1};
                        rcfg.homogeneous              = true;
                        rcfg.replicate_shared_experts = true;
                        mr->configure_tp(rcfg);
                        mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
                    }
                    maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/false, 4096u);
                    maya::e2e::ds4_tp_stage_exec st{};
                    st.ranks       = {m0.get(), m1.get()};
                    st.devs        = {0, 1};
                    st.layer_begin = 0u;
                    st.layer_end   = 2u;
                    st.holds_head  = true;
                    st.comm        = &comm;

                    ops.arm_fail_ds4_op(fail_dev, q4_ds4_moe_route);
                    bool threw = false;
                    const auto t0 = std::chrono::steady_clock::now();
                    try {
                        std::vector<float> lg;
                        maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_ab, 1u, false, false, true, nullptr, &lg);
                    } catch (const std::exception &) {
                        threw = true;
                    }
                    ops.disarm_ds4_op_fail();
                    const auto dt_ms =
                        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
                    require(threw && ops.ds4_op_fail_fired() && dt_ms < 5000,
                            "Part I-Live-2f: fused single-barrier T=1 FFN propagates throw on rank " +
                                std::to_string(fail_dev) + " without deadlock (dt=" + std::to_string(dt_ms) + "ms)");
                }
            }

            // (g) Opt-in end-of-prefill warmup when ALL `recent` slots were hit during Phase-1 prepare (re-touching
            //     LRU in ascending frequency order evicts lowest-M resident instead of highest-M resident),
            //     default PREFILL_WARM=0 disable check, zero-collision end-of-token Stage-B FIFO lockstep
            //     q4_queue_copy H2D dispatch on 2-rank TP, AND hard zero-disk-fault eviction guard.
            {
                // (g1) T=20 prefill hitting BOTH L0 recent residents {2 (M=10), 3 (M=1)} + cold {4,5 (M=10)}:
                //      opt-in MAYA_DS4_PREFILL_WARM_RECENT=8 warms {4} into recent, evicting M=1 {3} and keeping M=10 {2} & statics!
                ScopedEnv e_noborrow("MAYA_DS4_TP_BORROW", "0");
                ScopedEnv e_rc1("MAYA_DS4_RECENT", nullptr);
                ScopedEnv e_rc2("DS4_RECENT", nullptr);
                ScopedEnv e_p1("MAYA_DS4_RECENT_PRESEED", nullptr);
                ScopedEnv e_p2("DS4_RECENT_PRESEED", nullptr);
                std::vector<uint32_t> mixed_pf20;
                for (int i = 0; i < 10; ++i) mixed_pf20.push_back(3u);  // L0 cold {4, 5}, M=10 each
                for (int i = 0; i < 9; ++i) mixed_pf20.push_back(1u);   // L0 {1, 2}, recent 2 gets M=9
                mixed_pf20.push_back(2u);                               // L0 {2, 3}, recent 2 gets M=10, recent 3 gets M=1
                {
                    ScopedEnv e_pw1("MAYA_DS4_PREFILL_WARM_RECENT", "8");
                    ScopedEnv e_pw2("DS4_PREFILL_WARM_RECENT", nullptr);
                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                    gm.set_cpu_ram_lane(true, 2);
                    gm.set_expert_profile(prof_iso_path.string());
                    gm.set_ds4_exl3_vram_slots_cap(10u);  // L0: 2 static {0,1} + 2 recent {2,3}
                    gm.preload_weights();
                    gm.prepopulate_ds4_exl3_expert_cache();
                    const auto statics_init = gm.ds4_exl3_static_resident_keys();

                    (void) gm.forward(mixed_pf20.data(), static_cast<uint32_t>(mixed_pf20.size()));
                    const auto l0_rec_warm = filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u);
                    require(l0_rec_warm == std::vector<uint64_t>({key_of(0u, 2u), key_of(0u, 4u)}) &&
                                gm.ds4_exl3_static_resident_keys() == statics_init,
                            "Part I-Live-2g1: opt-in T=20 end-of-prefill warmup promotes {4} even when all recent slots "
                            "were hit during prepare, evicting M=1 {3} and keeping M=10 {2} + statics");
                }
                {
                    ScopedEnv e_pw1("MAYA_DS4_PREFILL_WARM_RECENT", nullptr);
                    ScopedEnv e_pw2("DS4_PREFILL_WARM_RECENT", nullptr);
                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                    gm.set_cpu_ram_lane(true, 2);
                    gm.set_expert_profile(prof_iso_path.string());
                    gm.set_ds4_exl3_vram_slots_cap(10u);
                    gm.preload_weights();
                    gm.prepopulate_ds4_exl3_expert_cache();
                    const auto l0_rec_init = filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u);

                    (void) gm.forward(mixed_pf20.data(), static_cast<uint32_t>(mixed_pf20.size()));
                    require(filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u) == l0_rec_init &&
                                gm.ds4_exl3_exp_promotions() == 0ull,
                            "Part I-Live-2g1: default PREFILL_WARM=0 disables end-of-prefill warmup");
                }

                // (g2) Zero-collision end-of-token Stage-B q4_queue_copy H2D dispatch on 2-rank TP:
                //      0 q4_queue_copy copies during layers 0..1 even when Stage-A finishes mid-token,
                //      Stage-B dispatches at end-of-token, and next token's ds4_tp_begin_step commits & hits VRAM!
                {
                    ScopedEnv e_ap("MAYA_DS4_ASYNC_PROMO", "1");
                    ScopedEnv e_w1("MAYA_DS4_RECENT_WIN", nullptr);
                    ScopedEnv e_w2("DS4_RECENT_WIN", nullptr);
                    ScopedEnv e_n1("MAYA_DS4_RECENT_NEED", nullptr);
                    ScopedEnv e_n2("DS4_RECENT_NEED", nullptr);
                    ScopedEnv e_f1("MAYA_DS4_RECENT_FILLS", nullptr);
                    ScopedEnv e_f2("DS4_RECENT_FILLS", nullptr);
                    ScopedEnv e_s1("MAYA_DS4_RECENT_STEP_CAP", nullptr);
                    ScopedEnv e_s2("DS4_RECENT_STEP_CAP", nullptr);

                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0, 1};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 0, false);
                    auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 1, false);
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                        mr->set_cpu_ram_lane(true, 2);
                        mr->set_expert_profile(prof_iso_path.string());
                        mr->set_ds4_exl3_vram_slots_cap(10u);  // L0: 2s+2r, L1: 2s+2r
                        maya::e2e::gpu_model::tp_rank_config rcfg{};
                        rcfg.tp_degree                = 2u;
                        rcfg.tp_rank                  = r;
                        rcfg.tp_devices               = {0, 1};
                        rcfg.homogeneous              = true;
                        rcfg.replicate_shared_experts = true;
                        mr->configure_tp(rcfg);
                        mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
                    }
                    maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/false, 4096u);
                    maya::e2e::ds4_tp_stage_exec st{};
                    st.ranks       = {m0.get(), m1.get()};
                    st.devs        = {0, 1};
                    st.layer_begin = 0u;
                    st.layer_end   = 2u;
                    st.holds_head  = true;
                    st.comm        = &comm;

                    const uint32_t tok_45 = 3u;  // L0 cold {4, 5}
                    std::vector<float> lg;

                    // Token 1: 1/12 hit (< NEED=2) -> 0 promos, preloads & prepopulates both ranks cleanly.
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_45, 1u, false, false, true, nullptr, &lg);

                    // Token 2 (direct step-by-step): L0 enqueues Stage-A for {4}; sleep 10ms so Stage-A is
                    // 100% READY before L1 prepare runs -> MUST issue 0 q4_queue_copy copies during L0..L1!
                    ops.reset_copy_queue_stats();
                    const uint32_t pos_t2 = m0->position();
                    m0->ds4_tp_begin_step(&tok_45, 1u);
                    m1->ds4_tp_begin_step(&tok_45, 1u);
                    for (uint32_t il = 0u; il < 2u; ++il) {
                        std::vector<float *> ar_mut = {
                            m0->ds4_tp_layer_attn(il, 1u, pos_t2),
                            m1->ds4_tp_layer_attn(il, 1u, pos_t2),
                        };
                        comm.all_reduce_sum(ar_mut, 128u, true);
                        std::vector<uint8_t> cg0, cg1;
                        m0->ds4_tp_layer_ffn_prepare(il, 1u, true, cg0);
                        m1->ds4_tp_layer_ffn_prepare(il, 1u, false, cg1);
                        std::vector<uint8_t> gcg(std::max(cg0.size(), cg1.size()), 0u);
                        for (size_t e = 0u; e < gcg.size(); ++e) {
                            if (e < cg0.size() && e < cg1.size() && cg0[e] && cg1[e]) gcg[e] = 1u;
                        }
                        ar_mut[0] = m0->ds4_tp_layer_ffn_execute(il, 1u, gcg);
                        ar_mut[1] = m1->ds4_tp_layer_ffn_execute(il, 1u, gcg);
                        comm.all_reduce_sum(ar_mut, 128u, true);
                        m0->ds4_tp_layer_post_ffn(il, 1u);
                        m1->ds4_tp_layer_post_ffn(il, 1u);
                        if (il == 0u) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        }
                    }
                    const uint64_t copy_during_layers = ops.copy_queue_calls();
                    require(copy_during_layers == 0ull &&
                                m0->ds4_exl3_async_promo_in_flight() >= 1u &&
                                m1->ds4_exl3_async_promo_in_flight() >= 1u,
                            "Part I-Live-2g2: multi-GPU TP launches 0 q4_queue_copy H2D copies during layer loop "
                            "even after Stage-A is ready mid-token (copy_during_layers=" +
                                std::to_string(copy_during_layers) + ")");

                    // End-of-token finish_step dispatches Stage-B q4_queue_copy H2D on both ranks!
                    m0->ds4_tp_finish_step(1u, true, false, false, true, nullptr, &lg, nullptr);
                    m1->ds4_tp_finish_step(1u, false, false, false, false, nullptr, nullptr, nullptr);
                    const uint64_t copy_after_finish = ops.copy_queue_calls();
                    require(copy_after_finish > 0ull,
                            "Part I-Live-2g2: end-of-token ds4_tp_finish_step dispatches deferred Stage-B H2D copies");

                    // Token 3 via run_ds4_multigroup_tp_step: ds4_tp_begin_step commits Token 2's H2D before L0
                    // so expert {4} hits VRAM on BOTH ranks, and layer loop STILL has 0 q4_queue_copy calls!
                    ops.arm_tp_layer_copy_watch(/*expected_hc_posts=*/8u);
                    const uint64_t r0_hits_before = m0->stats().ds4_exl3_exp_vram_hits;
                    const uint64_t r1_hits_before = m1->stats().ds4_exl3_exp_vram_hits;
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_45, 1u, false, false, true, nullptr, &lg);
                    ops.disarm_tp_layer_copy_watch();
                    const uint64_t r0_hits_t3 = m0->stats().ds4_exl3_exp_vram_hits - r0_hits_before;
                    const uint64_t r1_hits_t3 = m1->stats().ds4_exl3_exp_vram_hits - r1_hits_before;
                    const auto r0_l0_lru = m0->ds4_exl3_layer_recent_lru_keys(0u);
                    const auto r1_l0_lru = m1->ds4_exl3_layer_recent_lru_keys(0u);
                    const auto r0_l1_lru = m0->ds4_exl3_layer_recent_lru_keys(1u);
                    const auto r1_l1_lru = m1->ds4_exl3_layer_recent_lru_keys(1u);
                    require(ops.copy_queue_in_layer_window() == 0ull && r0_hits_t3 >= 1ull && r1_hits_t3 >= 1ull &&
                                r0_l0_lru == r1_l0_lru && r0_l1_lru == r1_l1_lru,
                            "Part I-Live-2g2: live run_ds4_multigroup_tp_step commits prior-token promo before L0 "
                            "with identical recent_lru across TP ranks and 0 q4_queue_copy calls during layer loop "
                            "(in_window=" + std::to_string(ops.copy_queue_in_layer_window()) + " r0_hits=" +
                                std::to_string(r0_hits_t3) + " r1_hits=" + std::to_string(r1_hits_t3) + ")");
                }

                // (g2-fifo) Multi-promo-per-token FIFO lockstep across 2 TP ranks (MAYA_DS4_RECENT_FILLS=2):
                //           promotes {4} then {5} in the SAME token on L0; next step commits in EXACT FIFO
                //           enqueue order so BOTH ranks have bit-identical MRU-to-LRU [key(0,5), key(0,4)]!
                {
                    ScopedEnv e_ap("MAYA_DS4_ASYNC_PROMO", "1");
                    ScopedEnv e_w1("MAYA_DS4_RECENT_WIN", "8");
                    ScopedEnv e_w2("DS4_RECENT_WIN", nullptr);
                    ScopedEnv e_n1("MAYA_DS4_RECENT_NEED", "2");
                    ScopedEnv e_n2("DS4_RECENT_NEED", nullptr);
                    ScopedEnv e_f1("MAYA_DS4_RECENT_FILLS", "2");
                    ScopedEnv e_f2("DS4_RECENT_FILLS", nullptr);
                    ScopedEnv e_s1("MAYA_DS4_RECENT_STEP_CAP", "8");
                    ScopedEnv e_s2("DS4_RECENT_STEP_CAP", nullptr);

                    q4::gpu_backend_options gopt{};
                    gopt.devices    = {0, 1};
                    gopt.repeatable = false;
                    Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                    auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 0, false);
                    auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst256.get(), *src256, *binder256, 2u,
                                                                     geom256, ops, 1, false);
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                        mr->set_cpu_ram_lane(true, 2);
                        mr->set_expert_profile(prof_iso_path.string());
                        mr->set_ds4_exl3_vram_slots_cap(10u);  // L0: 2s {0,1} + 2r {2,3}
                        maya::e2e::gpu_model::tp_rank_config rcfg{};
                        rcfg.tp_degree                = 2u;
                        rcfg.tp_rank                  = r;
                        rcfg.tp_devices               = {0, 1};
                        rcfg.homogeneous              = true;
                        rcfg.replicate_shared_experts = true;
                        mr->configure_tp(rcfg);
                        mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
                    }
                    maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/false, 4096u);
                    maya::e2e::ds4_tp_stage_exec st{};
                    st.ranks       = {m0.get(), m1.get()};
                    st.devs        = {0, 1};
                    st.layer_begin = 0u;
                    st.layer_end   = 2u;
                    st.holds_head  = true;
                    st.comm        = &comm;

                    const uint32_t tok_hit = 0u;  // L0 static {0, 1}
                    const uint32_t tok_45  = 3u;  // L0 cold {4, 5}
                    std::vector<float> lg;

                    // Token 1 (1/8) -> 0 promos; Token 2 (2/8) -> enqueues {4} then {5} on L0, dispatched after lm_head!
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_45, 1u, false, false, true, nullptr, &lg);
                    ops.arm_tp_layer_copy_watch(/*expected_hc_posts=*/8u);
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_45, 1u, false, false, true, nullptr, &lg);
                    ops.disarm_tp_layer_copy_watch();
                    const uint64_t t2_in_win = ops.copy_queue_in_layer_window();
                    const uint64_t t2_copies = ops.copy_queue_calls();

                    // Token 3 (tok_hit): ds4_tp_begin_step commits {4} then {5} in EXACT FIFO order ->
                    // MRU-to-LRU on BOTH ranks MUST be [key(0,5), key(0,4)]!
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_hit, 1u, false, false, true, nullptr, &lg);
                    const auto r0_l0_lru = m0->ds4_exl3_layer_recent_lru_keys(0u);
                    const auto r1_l0_lru = m1->ds4_exl3_layer_recent_lru_keys(0u);
                    const auto r0_l1_lru = m0->ds4_exl3_layer_recent_lru_keys(1u);
                    const auto r1_l1_lru = m1->ds4_exl3_layer_recent_lru_keys(1u);
                    const std::vector<uint64_t> expected_l0_lru = {key_of(0u, 5u), key_of(0u, 4u)};
                    require(t2_in_win == 0ull && t2_copies > 0ull &&
                                r0_l0_lru == expected_l0_lru && r1_l0_lru == expected_l0_lru &&
                                r0_l1_lru == r1_l1_lru,
                            "Part I-Live-2g2-fifo: FIFO Stage-B dispatch & start-of-step commit keep exact "
                            "bit-identical MRU-to-LRU [5, 4] across both TP ranks with 0 in-layer copy collisions");

                    // Token 4 (tok_45): BOTH {4, 5} hit VRAM on BOTH ranks!
                    const uint64_t r0_h0 = m0->stats().ds4_exl3_exp_vram_hits;
                    const uint64_t r1_h0 = m1->stats().ds4_exl3_exp_vram_hits;
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_45, 1u, false, false, true, nullptr, &lg);
                    require((m0->stats().ds4_exl3_exp_vram_hits - r0_h0) >= 2ull &&
                                (m1->stats().ds4_exl3_exp_vram_hits - r1_h0) >= 2ull,
                            "Part I-Live-2g2-fifo: both FIFO-committed experts {4, 5} hit VRAM on both TP ranks");
                }

                // (g3) Hard zero-disk-fault eviction guard: never evict a valid `recent` victim absent from
                //      Exl3NumaColdStore when remaining cold-store capacity < 32 MiB (both sync & async paths),
                //      while permitting eviction cleanly once Pass-2 caches those victims in Exl3NumaColdStore!
                {
                    ScopedEnv e_strict("MAYA_DS4_STRICT_EVICT_SAFE", "1");
                    ScopedEnv e_numa("MAYA_DS4_EXL3_NUMA_COPY", "1");
                    ScopedEnv e_w1("MAYA_DS4_RECENT_WIN", "8");
                    ScopedEnv e_w2("DS4_RECENT_WIN", nullptr);
                    ScopedEnv e_n1("MAYA_DS4_RECENT_NEED", "2");
                    ScopedEnv e_n2("DS4_RECENT_NEED", nullptr);
                    ScopedEnv e_f1("MAYA_DS4_RECENT_FILLS", "1");
                    ScopedEnv e_f2("DS4_RECENT_FILLS", nullptr);
                    ScopedEnv e_s1("MAYA_DS4_RECENT_STEP_CAP", "8");
                    ScopedEnv e_s2("DS4_RECENT_STEP_CAP", nullptr);
                    const uint32_t tok_45 = 3u;  // L0 cold {4, 5}

                    for (bool async_p : {false, true}) {
                        ScopedEnv e_ap("MAYA_DS4_ASYNC_PROMO", async_p ? "1" : "0");
                        ScopedEnv e_eager("MAYA_DS4_EXL3_EAGER_COLD", "0");
                        q4::gpu_backend_options gopt{};
                        gopt.devices    = {0};
                        gopt.repeatable = false;
                        Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                        maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                        gm.set_cpu_ram_lane(true, 2);
                        gm.set_expert_profile(prof_iso_path.string());
                        gm.set_ds4_exl3_vram_slots_cap(10u);    // L0: 2s {0,1} + 2r {2,3}
                        gm.set_ram_budget_cap(512ull << 10);    // 512 KiB < 32 MiB; Pass-2 skipped -> {2,3} NOT in cold_store
                        gm.preload_weights();
                        gm.prepopulate_ds4_exl3_expert_cache();
                        const auto l0_rec_init = filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u);
                        for (int s = 0; s < 3; ++s) (void) gm.forward(&tok_45, 1u);
                        require(gm.ds4_exl3_exp_promotions() == 0ull &&
                                    filter_layer(gm.ds4_exl3_recent_resident_keys(), 0u) == l0_rec_init,
                                std::string("Part I-Live-2g3: hard zero-disk-fault guard blocks evicting uncached recent "
                                            "victims when cold_store remaining < 32 MiB (async=") +
                                    (async_p ? "1)" : "0)"));
                    }
                    // Contrast control: Pass-2 caches {2, 3} in cold_store (even under 4 MiB < 32 MiB cap) ->
                    // eviction is 100% RAM-backed (0 disk faults) and promotion succeeds cleanly!
                    {
                        ScopedEnv e_ap("MAYA_DS4_ASYNC_PROMO", "0");
                        ScopedEnv e_eager("MAYA_DS4_EXL3_EAGER_COLD", "1");
                        q4::gpu_backend_options gopt{};
                        gopt.devices    = {0};
                        gopt.repeatable = false;
                        Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
                        maya::e2e::gpu_model gm(mod, inst256.get(), *src256, *binder256, 2u, geom256, ops, 0, false);
                        gm.set_cpu_ram_lane(true, 2);
                        gm.set_expert_profile(prof_iso_path.string());
                        gm.set_ds4_exl3_vram_slots_cap(10u);
                        gm.set_ram_budget_cap(4ull << 20);
                        gm.preload_weights();
                        gm.prepopulate_ds4_exl3_expert_cache();
                        for (int s = 0; s < 2; ++s) (void) gm.forward(&tok_45, 1u);
                        require(gm.ds4_exl3_exp_promotions() >= 1ull,
                                "Part I-Live-2g3: cached recent victims in Exl3NumaColdStore remain cleanly evictable");
                    }
                }
            }
        }
    }

    // -------------------------------------------------------------------------
    // Part F (R8-1 P0): Zero-slot EXL3 rejection under CPU-off (MAYA_Q4_CPU_RAM_LANE=0)
    // across solo T=1, solo multi-row T>1 (grouped & ungrouped), and unsliced 2-rank EXL3
    // (n_ff=128, tp_degree=2), for BOTH explicit zero cap AND constrained DeviceMemoryLedger,
    // compared against CPU-enabled zero-slot and 1-slot overflow controls.
    // -------------------------------------------------------------------------
    {
        const uint32_t tok_t1 = 0u;  // routes to experts {0, 1}
        const std::vector<uint32_t> toks_t4 = {0u, 2u, 3u, 4u};  // covers all 8 experts {0..7}

        // Reference outputs (cap=18, CPU enabled, repeatable=true) for solo T=1 and solo T=4.
        std::vector<float> ref_f_t1, ref_f_t4;
        uint64_t solo_zero_ledger_bytes = 0u;
        {
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = true;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            maya::e2e::gpu_model gm_ref(mod, inst.get(), *src, *binder, 2u, geom, ops, 0, true);
            gm_ref.set_cpu_ram_lane(true, 2);
            gm_ref.set_ds4_exl3_vram_slots_cap(18u);
            gm_ref.preload_weights();
            ref_f_t1 = gm_ref.forward(&tok_t1, 1u);
        }
        {
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = true;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            maya::e2e::gpu_model gm_ref(mod, inst.get(), *src, *binder, 2u, geom, ops, 0, true);
            gm_ref.set_cpu_ram_lane(true, 2);
            gm_ref.set_ds4_exl3_vram_slots_cap(18u);
            gm_ref.preload_weights();
            gm_ref.forward_all(toks_t4.data(), static_cast<uint32_t>(toks_t4.size()),
                               /*record_window=*/false, &ref_f_t4, nullptr);
        }
        // Probe exact device bytes needed for dense weights + KV + T=4 scratch with 0 EXL3 slots,
        // so the constrained-ledger fixtures cleanly hit 0 EXL3 slots from DeviceMemoryLedger headroom
        // while still completing preload_weights() and reaching MoE dispatch.
        {
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = true;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            maya::e2e::gpu_model gm_probe(mod, inst.get(), *src, *binder, 2u, geom, ops, 0, true);
            gm_probe.set_cpu_ram_lane(true, 2);
            gm_probe.set_ds4_exl3_vram_slots_cap(0u);
            gm_probe.preload_weights();
            std::vector<float> tmp_all;
            gm_probe.forward_all(toks_t4.data(), static_cast<uint32_t>(toks_t4.size()),
                                 /*record_window=*/false, &tmp_all, nullptr);
            const auto ldg = gm_probe.device_memory_ledger();
            const auto *le = ldg.find(0);
            solo_zero_ledger_bytes = le ? le->allocated_bytes : gm_probe.stats().device_bytes_allocated;
        }
        const uint64_t tight_ledger_budget = solo_zero_ledger_bytes + (2ull << 20);

        // Helper for solo tests (explicit zero cap vs constrained ledger, T=1 vs T=4, CPU off vs CPU on vs 1-slot).
        auto run_solo_r8_case = [&](const char *label, bool use_env_cpu_off, bool api_cpu_on, bool grouped_pf,
                                    bool constrained_ledger, uint32_t explicit_cap, bool multi_row,
                                    bool expect_reject) {
            ScopedEnv e_cpu("MAYA_Q4_CPU_RAM_LANE", use_env_cpu_off ? "0" : "1");
            ScopedEnv e_gpf("MAYA_DS4_EXL3_GROUPED_PF", grouped_pf ? "1" : "0");
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0};
            gopt.repeatable = true;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            maya::e2e::gpu_model gm(mod, inst.get(), *src, *binder, 2u, geom, ops, 0, true);
            if (!use_env_cpu_off) {
                gm.set_cpu_ram_lane(api_cpu_on, 2);
            }
            if (constrained_ledger) {
                gm.set_planned_max_context(65536u);
                gm.set_planned_prefill_chunk(1024u);
                gm.set_device_memory_budget(tight_ledger_budget);
            } else {
                gm.set_ds4_exl3_vram_slots_cap(explicit_cap);
            }
            gm.preload_weights();
            const uint32_t want_slots = constrained_ledger ? 0u : explicit_cap;
            require(gm.ds4_exl3_active_vram_slots() == want_slots && gm.ds4_exl3_stream_slot_count() == 0u,
                    std::string("R8-1 P0 solo slot setup [") + label + "] active=" +
                        std::to_string(gm.ds4_exl3_active_vram_slots()) + " stream=" +
                        std::to_string(gm.ds4_exl3_stream_slot_count()));

            std::vector<float> got;
            bool threw = false;
            try {
                if (multi_row) {
                    gm.forward_all(toks_t4.data(), static_cast<uint32_t>(toks_t4.size()),
                                   /*record_window=*/false, &got, nullptr);
                } else {
                    got = gm.forward(&tok_t1, 1u);
                }
            } catch (const std::exception &) {
                threw = true;
            }

            if (expect_reject) {
                require(threw && got.empty() && gm.position() == 0u,
                        std::string("R8-1 P0 solo clean rejection [") + label + "] threw=" +
                            std::to_string(threw) + " got_sz=" + std::to_string(got.size()) +
                            " pos=" + std::to_string(gm.position()));
            } else {
                const auto &ref = multi_row ? ref_f_t4 : ref_f_t1;
                const size_t nrows = multi_row ? toks_t4.size() : 1u;
                const float d      = (!threw && got.size() == ref.size())
                                         ? max_abs_diff(ref.data(), got.data(), ref.size())
                                         : 999.0f;
                const double cos_v = (!threw && got.size() == ref.size())
                                         ? min_row_cosine(ref.data(), got.data(), nrows, 128u)
                                         : 0.0;
                require(!threw && got.size() == ref.size() && gm.position() == nrows &&
                            d < 5e-4f && cos_v > 0.999999,
                        std::string("R8-1 P0 solo control parity [") + label + "] threw=" +
                            std::to_string(threw) + " d=" + std::to_string(d) +
                            " cos=" + std::to_string(cos_v));
            }
        };

        // F1: Solo T=1 & T>1 rejections with MAYA_Q4_CPU_RAM_LANE=0 (explicit zero cap AND constrained ledger)
        // plus API set_cpu_ram_lane(false) explicit zero cap.
        run_solo_r8_case("solo T=1 explicit zero cap CPU-off env", true, true, false, false, 0u, false, true);
        run_solo_r8_case("solo T=4 grouped explicit zero cap CPU-off env", true, true, true, false, 0u, true, true);
        run_solo_r8_case("solo T=4 ungrouped explicit zero cap CPU-off env", true, true, false, false, 0u, true, true);
        run_solo_r8_case("solo T=1 constrained ledger CPU-off env", true, true, false, true, 0u, false, true);
        run_solo_r8_case("solo T=4 grouped constrained ledger CPU-off env", true, true, true, true, 0u, true, true);
        run_solo_r8_case("solo T=4 ungrouped constrained ledger CPU-off env", true, true, false, true, 0u, true, true);
        run_solo_r8_case("solo T=1 explicit zero cap set_cpu_ram_lane(false)", false, false, false, false, 0u, false, true);

        // F2: Solo CPU-enabled zero-slot controls (explicit zero & constrained ledger) + 1-slot overflow controls.
        run_solo_r8_case("solo T=1 explicit zero cap CPU-on control", false, true, false, false, 0u, false, false);
        run_solo_r8_case("solo T=4 explicit zero cap CPU-on control", false, true, true, false, 0u, true, false);
        run_solo_r8_case("solo T=1 constrained ledger CPU-on control", false, true, false, true, 0u, false, false);
        run_solo_r8_case("solo T=4 constrained ledger CPU-on control", false, true, true, true, 0u, true, false);
        run_solo_r8_case("solo T=1 1-slot overflow CPU-off control", true, true, false, false, 1u, false, false);
        run_solo_r8_case("solo T=4 1-slot overflow CPU-off control", true, true, false, false, 1u, true, false);

        // F3: Unsliced 2-rank EXL3 expert-parallel (n_ff=128, tp_degree=2 -> !ds4_exl3_tp_sliced()):
        // rejections with explicit zero cap AND constrained ledger under MAYA_Q4_CPU_RAM_LANE=0,
        // plus CPU-enabled zero-slot and 1-slot overflow controls matching solo reference!
        auto run_unsliced_ep_r8_case = [&](const char *label, bool use_env_cpu_off, bool constrained_ledger,
                                           uint32_t cap0, uint32_t cap1, bool multi_row, bool expect_reject) {
            ScopedEnv e_cpu("MAYA_Q4_CPU_RAM_LANE", use_env_cpu_off ? "0" : "1");
            q4::gpu_backend_options gopt{};
            gopt.devices    = {0, 1};
            gopt.repeatable = true;
            Exl3EmuDevOps ops(q4::make_gpu_native_test_ops(gopt));
            auto m0 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, *binder, 2u, geom, ops, 0, true);
            auto m1 = std::make_unique<maya::e2e::gpu_model>(mod, inst.get(), *src, *binder, 2u, geom, ops, 1, true);
            for (uint32_t r = 0u; r < 2u; ++r) {
                maya::e2e::gpu_model *mr = (r == 0u) ? m0.get() : m1.get();
                if (!use_env_cpu_off) mr->set_cpu_ram_lane(true, 2);
                if (constrained_ledger) {
                    mr->set_planned_max_context(65536u);
                    mr->set_planned_prefill_chunk(1024u);
                    mr->set_device_memory_budget(tight_ledger_budget);
                } else {
                    mr->set_ds4_exl3_vram_slots_cap(r == 0u ? cap0 : cap1);
                }
                maya::e2e::gpu_model::tp_rank_config rcfg{};
                rcfg.tp_degree                = 2u;
                rcfg.tp_rank                  = r;
                rcfg.tp_devices               = {0, 1};
                rcfg.homogeneous              = true;
                rcfg.replicate_shared_experts = false;
                mr->configure_tp(rcfg);
                mr->set_stage_roles(0u, 2u, /*is_first=*/true, /*is_last=*/true, /*holds_head=*/(r == 0u));
            }
            maya::exec::MultiGpuAllReduce comm(ops, {0, 1}, /*root_rank=*/0, /*repeatable=*/true, 1024u * 128u);
            maya::e2e::ds4_tp_stage_exec st{};
            st.ranks       = {m0.get(), m1.get()};
            st.devs        = {0, 1};
            st.layer_begin = 0u;
            st.layer_end   = 2u;
            st.holds_head  = true;
            st.comm        = &comm;

            m0->preload_weights();
            m1->preload_weights();
            require(!m0->ds4_exl3_tp_sliced() && !m1->ds4_exl3_tp_sliced(),
                    std::string("R8-1 P0 unsliced EP active [") + label + "]");
            if (constrained_ledger) {
                require(m0->ds4_exl3_active_vram_slots() == 0u && m1->ds4_exl3_active_vram_slots() == 0u &&
                            m0->ds4_exl3_stream_slot_count() == 0u && m1->ds4_exl3_stream_slot_count() == 0u,
                        std::string("R8-1 P0 unsliced EP constrained ledger yielded 0 slots [") + label + "]");
            }

            std::vector<float> got;
            bool threw = false;
            try {
                if (multi_row) {
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, toks_t4.data(),
                                                          static_cast<uint32_t>(toks_t4.size()),
                                                          /*all_logits=*/true, /*want_argmax=*/false,
                                                          /*want_logits=*/true, nullptr, &got);
                } else {
                    maya::e2e::run_ds4_multigroup_tp_step(ops, {st}, &tok_t1, 1u,
                                                          /*all_logits=*/false, /*want_argmax=*/false,
                                                          /*want_logits=*/true, nullptr, &got);
                }
            } catch (const std::exception &) {
                threw = true;
            }

            if (expect_reject) {
                require(threw && got.empty() && m0->position() == 0u && m1->position() == 0u,
                        std::string("R8-1 P0 unsliced 2-rank clean rejection [") + label + "] threw=" +
                            std::to_string(threw) + " got_sz=" + std::to_string(got.size()) +
                            " pos=(" + std::to_string(m0->position()) + "," + std::to_string(m1->position()) + ")");
            } else {
                const auto &ref = multi_row ? ref_f_t4 : ref_f_t1;
                const size_t nrows = multi_row ? toks_t4.size() : 1u;
                const float d      = (!threw && got.size() == ref.size())
                                         ? max_abs_diff(ref.data(), got.data(), ref.size())
                                         : 999.0f;
                const double cos_v = (!threw && got.size() == ref.size())
                                         ? min_row_cosine(ref.data(), got.data(), nrows, 128u)
                                         : 0.0;
                require(!threw && got.size() == ref.size() && m0->position() == nrows && m1->position() == nrows &&
                            d < 5e-4f && cos_v > 0.999999,
                        std::string("R8-1 P0 unsliced 2-rank control parity [") + label + "] threw=" +
                            std::to_string(threw) + " d=" + std::to_string(d) +
                            " cos=" + std::to_string(cos_v));
            }
        };

        run_unsliced_ep_r8_case("unsliced 2-rank T=1 explicit (0,0) CPU-off", true, false, 0u, 0u, false, true);
        run_unsliced_ep_r8_case("unsliced 2-rank T=4 explicit (0,0) CPU-off", true, false, 0u, 0u, true, true);
        run_unsliced_ep_r8_case("unsliced 2-rank T=1 asymmetric (0,2) CPU-off", true, false, 0u, 2u, false, true);
        run_unsliced_ep_r8_case("unsliced 2-rank T=1 constrained ledger CPU-off", true, true, 0u, 0u, false, true);
        run_unsliced_ep_r8_case("unsliced 2-rank T=4 constrained ledger CPU-off", true, true, 0u, 0u, true, true);
        run_unsliced_ep_r8_case("unsliced 2-rank T=1 explicit (0,0) CPU-on control", false, false, 0u, 0u, false, false);
        run_unsliced_ep_r8_case("unsliced 2-rank T=4 explicit (0,0) CPU-on control", false, false, 0u, 0u, true, false);
        run_unsliced_ep_r8_case("unsliced 2-rank T=1 constrained ledger CPU-on control", false, true, 0u, 0u, false, false);
        run_unsliced_ep_r8_case("unsliced 2-rank T=4 constrained ledger CPU-on control", false, true, 0u, 0u, true, false);
        run_unsliced_ep_r8_case("unsliced 2-rank T=1 1-slot overflow CPU-off control", true, false, 1u, 1u, false, false);
        run_unsliced_ep_r8_case("unsliced 2-rank T=4 1-slot overflow CPU-off control", true, false, 1u, 1u, true, false);
    }
}
#endif  // Q4_TEST_HAS_EMU

}  // namespace

int main() {
    try {
        std::printf("=== Phase 6 Hotfix 3 C++ Unit Tests ===\n");
        test_tp_worker_watchdog_resolution();
        test_q4_0_cpu_lane_and_sprint();
        test_hetero_lead_helper_nested_bracket_parse();
        test_ds4_exl3_promos_cold_store_and_4x_budget();
#if defined(Q4_TEST_HAS_EMU)
        test_ds4_tp2_planned_max_context_kv_agreement();
        test_moevf_masked_slot_emu_parity();
        test_ds4_exl3_slot_reservation_chunking_and_tp_rollback();
#endif
        std::printf("=== Result: %s (passed=%d, failed=%d) ===\n",
                    g_fail == 0 ? "ALL PASS" : "FAILED", g_pass, g_fail);
        return g_fail == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "UNHANDLED EXCEPTION: %s\n", e.what());
        return 1;
    }
}
