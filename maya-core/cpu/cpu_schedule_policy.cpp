// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// cpu_schedule_policy.cpp - Shared CPU worker-count default (#1957) and
// deterministic cache-off repeatable scheduling / reduction policy (#2073).

#include "cpu_schedule_policy.h"

#include "q4_cpu_kernels.h"
#include "q4_threads.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdlib>
#include <string>
#include <thread>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

namespace q4 {
namespace cpu {

namespace {

// -1 = unset (defer to env), 0 = explicitly off, 1 = explicitly on.
std::atomic<int> g_repeatable_override{-1};

int parse_positive_env(const char * name) noexcept {
    const char * raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return 0;
    }
    char *     end = nullptr;
    const long v   = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0' || v <= 0) {
        return 0;
    }
    return v > 4096L ? 4096 : static_cast<int>(v);
}

bool parse_truthy_env(const char * name) noexcept {
    const char * raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    std::string s(raw);
    for (char & c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

}  // namespace

int select_default_worker_threads(const WorkerDefaultInput & in) noexcept {
    if (in.explicit_threads > 0) {
        return std::min(in.explicit_threads, 4096);
    }
    if (in.env_threads > 0) {
        return std::min(in.env_threads, 4096);
    }
    if (in.calibrated > 0) {
        return std::min(in.calibrated, 4096);
    }
    const int phys = std::max(1, in.physical_cores);
    const int logi = std::max(1, in.logical_cpus);
    // #1957: Never oversubscribe hyperthreads; on <= 8-core physical hosts use the exact physical core count.
    if (phys <= 8) {
        return std::min(phys, logi);
    }
    return std::min(phys, logi);
}

int select_hybrid_worker_threads(int physical_cores, int logical_cpus, int explicit_threads, int env_threads,
                                 int max_cap) noexcept {
    const int cap = std::max(1, max_cap);
    if (explicit_threads > 0) {
        return std::clamp(explicit_threads, 1, cap);
    }
    if (env_threads > 0) {
        return std::clamp(env_threads, 1, cap);
    }
    const int phys = std::max(1, physical_cores);
    const int logi = std::max(1, logical_cpus);
    const int base = std::min(phys, logi);
    if (base <= 8) {
        return std::clamp(base, 1, cap);
    }
    return std::clamp(base, 1, cap);
}

int resolve_default_worker_threads(int explicit_threads, int calibrated_threads) noexcept {
    WorkerDefaultInput in{};
    in.physical_cores   = q4::physical_core_count();
    in.logical_cpus     = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    in.explicit_threads = explicit_threads;
    in.env_threads      = parse_positive_env("MAYA_CPU_THREADS");
    in.calibrated       = calibrated_threads;
    return select_default_worker_threads(in);
}

int resolve_hybrid_worker_threads(int explicit_threads, int max_cap) noexcept {
    const int phys = q4::physical_core_count();
    const int logi = static_cast<int>(std::max(1u, std::thread::hardware_concurrency()));
    int       env  = parse_positive_env("MAYA_CPU_RAM_LANE_THREADS");
    if (env <= 0) {
        env = parse_positive_env("MAYA_CPU_THREADS");
    }
    return select_hybrid_worker_threads(phys, logi, explicit_threads, env, max_cap);
}

bool cpu_repeatable_mode_enabled() noexcept {
    const int ov = g_repeatable_override.load(std::memory_order_acquire);
    if (ov >= 0) {
        return ov != 0;
    }
    return parse_truthy_env("MAYA_CPU_REPEATABLE") || parse_truthy_env("MAYA_CPU_CACHE_OFF");
}

void set_cpu_repeatable_mode(bool enabled) noexcept {
    g_repeatable_override.store(enabled ? 1 : 0, std::memory_order_release);
}

ScopedCpuRepeatableMode::ScopedCpuRepeatableMode(bool enabled) noexcept
    : prev_state_(g_repeatable_override.exchange(enabled ? 1 : 0, std::memory_order_acq_rel)) {}

ScopedCpuRepeatableMode::~ScopedCpuRepeatableMode() noexcept {
    g_repeatable_override.store(prev_state_, std::memory_order_release);
}

std::vector<ChunkRange> deterministic_chunk_ranges(int64_t total_items, int64_t chunk_size) {
    std::vector<ChunkRange> out;
    if (total_items <= 0) {
        return out;
    }
    const int64_t step = std::max<int64_t>(1, chunk_size);
    const int64_t cnt  = (total_items + step - 1) / step;
    out.reserve(static_cast<size_t>(cnt));
    for (int64_t b = 0; b < total_items; b += step) {
        out.push_back(ChunkRange{b, std::min(total_items, b + step)});
    }
    return out;
}

float deterministic_reduce_f32(const float * values, int64_t n) noexcept {
    if (values == nullptr || n <= 0) {
        return 0.0f;
    }
    float   acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    int64_t i      = 0;
    for (; i + 8 <= n; i += 8) {
        for (int k = 0; k < 8; ++k) {
            acc[k] = acc[k] + values[i + k];
        }
    }
    float sum = k_reduce8(acc);
    for (; i < n; ++i) {
        sum = sum + values[i];
    }
    return sum;
}

}  // namespace cpu
}  // namespace q4
