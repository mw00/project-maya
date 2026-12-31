// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// hy4_v1243_guards.cpp - Implementation of v1.2.43 Hy4.1-Flash route/memo & skip_xf32 guards.

#include "hy4_v1243_guards.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <process.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace maya::hy4 {

bool prompt_route_chunk_eligible(int T, int Tc) {
    if (T <= 0 || Tc <= 0) return false;
    const int min_t = std::min(Tc, kRouteMinTimedChunk);
    return T >= min_t;
}

bool route_persist_ctx_safe(int64_t max_ctx, bool kv_streaming_active) {
    if (kv_streaming_active) return false;
    if (max_ctx >= kRoutePersistMaxCtx) return false;
    return true;
}

bool prompt_route_rates_sane(double lane_us,
                             const std::vector<double> &str_us,
                             const std::vector<int> &layers,
                             const std::vector<double> &h2d_gbs,
                             double probe_lane_us) {
    if (!std::isfinite(lane_us) || lane_us < 0.05 || lane_us > 5000.0) return false;
    if (std::isfinite(probe_lane_us) && probe_lane_us > 0.0) {
        if (lane_us > 8.0 * probe_lane_us || lane_us < 0.05 * probe_lane_us) return false;
    }
    if (str_us.size() != layers.size()) return false;
    bool any_active = false;
    for (size_t gi = 0; gi < layers.size(); ++gi) {
        const double su = str_us[gi];
        if (!std::isfinite(su)) return false;
        if (layers[gi] <= 0) {
            if (su < 0.0) return false;
            continue;
        }
        any_active = true;
        if (su < 1.0 || su > 5000.0) return false;
        if (gi < h2d_gbs.size() && std::isfinite(h2d_gbs[gi]) && h2d_gbs[gi] >= 1.0) {
            const double ideal_us_per_mb = 1000.0 / h2d_gbs[gi];
            if (su > 10.0 * ideal_us_per_mb || su < 0.25 * ideal_us_per_mb) return false;
        }
    }
    return any_active;
}

bool q4x_memo_sane(double us_with, double us_without, double probe_lane_us) {
    if (!std::isfinite(us_with) || !std::isfinite(us_without)) return false;
    if (us_with < 0.05 || us_with > 20000.0 || us_without < 0.05 || us_without > 20000.0) return false;
    if (std::isfinite(probe_lane_us) && probe_lane_us > 0.0) {
        if (us_with > 10.0 * probe_lane_us || us_without > 10.0 * probe_lane_us) return false;
    }
    return true;
}

bool fetch_memo_sane(int copied_layers, int total_lane_layers, double ms_lane, double ms_gpu, double ms_mix) {
    if (total_lane_layers > 0 && copied_layers < total_lane_layers) return false;
    if (!std::isfinite(ms_lane) || !std::isfinite(ms_gpu) || !std::isfinite(ms_mix)) return false;
    if (ms_lane <= 0.0 || ms_lane > 60000.0) return false;
    if (ms_gpu < 0.0 || ms_gpu > 60000.0) return false;
    if (ms_mix < 0.0 || ms_mix > 60000.0) return false;
    return true;
}

std::string route_temp_path(const std::string &dst) {
    static std::atomic<uint64_t> seq{0};
    const uint64_t id = ++seq;
#if defined(_WIN32)
    const unsigned long pid = (unsigned long) _getpid();
#else
    const unsigned long pid = (unsigned long) getpid();
#endif
    return dst + ".tmp." + std::to_string(pid) + "." + std::to_string(id);
}

bool atomic_write_route_file(const std::string &dst, const std::string &content) {
    if (dst.empty()) return false;
    const std::string tmp = route_temp_path(dst);
    std::FILE *f = std::fopen(tmp.c_str(), "wb");
    if (f == nullptr) return false;
    const size_t n = content.size();
    const bool wrote = (n == 0u) || (std::fwrite(content.data(), 1, n, f) == n);
    const bool flushed = (std::fflush(f) == 0);
    const bool closed = (std::fclose(f) == 0);
    if (!wrote || !flushed || !closed) {
        (void) std::remove(tmp.c_str());
        return false;
    }
#if defined(_WIN32)
    const bool ok = (MoveFileExA(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) != 0);
    if (!ok) (void) std::remove(tmp.c_str());
    return ok;
#else
    const bool ok = (std::rename(tmp.c_str(), dst.c_str()) == 0);
    if (!ok) (void) std::remove(tmp.c_str());
    return ok;
#endif
}

bool allow_skip_xf32(const SkipXf32Input &in) {
    if (in.hs_on || in.hs_peer) return false;
    if (!in.router_is_bf16) return false;
    return in.rdown_quantized && in.sh_gate_quantized && in.sh_up_quantized;
}

bool allow_skip_xa32(const SkipXa32Input &in) {
    return in.q_a_quantized && in.kv_a_quantized && in.gate_quantized;
}

bool allow_parallel_batch_graph(int n_slots, int n_gpus, bool all_slots_resident_kv, bool has_cpu_lane_fallback) {
    if (n_slots < 2 || n_slots > 16) return false;
    if (n_gpus < 1 || n_gpus > 2) return false;
    if (!all_slots_resident_kv || has_cpu_lane_fallback) return false;
    return true;
}

}  // namespace maya::hy4
