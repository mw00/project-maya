// src/hy4/hy4_route_guard.hpp - pure C++ validation and atomic persistence guards for #1328 route memo files
// (hy4-prompt-route.txt, hy4-cpu-lane.txt, hy4-gpu-fetch.txt).
//
// Prevents a single degraded, tiny-chunk, partial-RAM, or extreme long-context (e.g. 512K) run from persisting
// poisoned timings that permanently slow down subsequent normal prompts, and rejects corrupted/out-of-range
// memo entries on load.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace hy4 {

inline constexpr int64_t kRoutePersistMaxCtx = 131072;   // do not persist route calibration from >=128K stress runs
inline constexpr int kRouteMinTimedChunk = 256;          // do not time tiny partial prompt chunks for route rates

/// Whether a prompt chunk of T tokens (with configured chunk Tc) is large enough to produce representative
/// per-MB streaming and per-entry CPU-lane timings (tiny prompts inflate fixed per-layer sync/launch overhead).
inline bool prompt_route_chunk_eligible(int T, int Tc) {
    if (T <= 0 || Tc <= 0) return false;
    const int min_t = std::min(Tc, kRouteMinTimedChunk);
    return T >= min_t;
}

/// Whether this engine run's memory configuration is safe to persist to shared PC-wide route/memo files.
/// Extreme long-context (>=128K) or active KV-streaming runs can experience page-cache eviction or memory
/// pressure that is unrepresentative of normal prompts; they still run and settle in-memory for their own session.
inline bool route_persist_ctx_safe(int64_t max_ctx, bool kv_streaming_active) {
    if (kv_streaming_active) return false;
    if (max_ctx >= kRoutePersistMaxCtx) return false;
    return true;
}

/// Validate prompt-route rates (CPU lane us/expert-token and each active GPU's streaming us/MB) both before
/// persisting and when loading from hy4-prompt-route.txt. Rejects NaN/Inf, non-positive values, extreme
/// physical outliers (e.g. swap/disk thrashing), and measurements wildly inconsistent with load-time H2D
/// bandwidth or CPU-lane probes.
inline bool prompt_route_rates_sane(double lane_us, const std::vector<double>& str_us, const std::vector<int>& layers,
                                    const std::vector<double>& h2d_gbs, double probe_lane_us = 0.0) {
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

/// Validate hy4-cpu-lane.txt 4-bit expert copy trial timings (us/expert with and without copies).
inline bool q4x_memo_sane(double us_with, double us_without, double probe_lane_us = 0.0) {
    if (!std::isfinite(us_with) || !std::isfinite(us_without)) return false;
    if (us_with < 0.05 || us_with > 20000.0 || us_without < 0.05 || us_without > 20000.0) return false;
    if (std::isfinite(probe_lane_us) && probe_lane_us > 0.0) {
        if (us_with > 10.0 * probe_lane_us || us_without > 10.0 * probe_lane_us) return false;
    }
    return true;
}

/// Validate hy4-gpu-fetch.txt measurement before persisting or loading.
/// Refuses to persist if RAM pressure prevented copying all CPU-lane layers (e.g. a 512K-context start
/// whose reduced RAM headroom only pinned a subset of layers, which would otherwise share fetch_key).
inline bool fetch_memo_sane(int copied_layers, int total_lane_layers, double ms_lane, double ms_gpu, double ms_mix) {
    if (total_lane_layers > 0 && copied_layers < total_lane_layers) return false;
    if (!std::isfinite(ms_lane) || !std::isfinite(ms_gpu) || !std::isfinite(ms_mix)) return false;
    if (ms_lane <= 0.0 || ms_lane > 60000.0) return false;
    if (ms_gpu < 0.0 || ms_gpu > 60000.0) return false;
    if (ms_mix < 0.0 || ms_mix > 60000.0) return false;
    return true;
}

/// Unique per-process temporary path beside `dst` so concurrent writers never collide on a shared ".new" file.
inline std::string route_temp_path(const std::string& dst) {
#if defined(_WIN32)
    const long pid = (long) _getpid();
#else
    const long pid = (long) getpid();
#endif
    return dst + ".tmp." + std::to_string(pid);
}

/// Replace `dst` with `tmp` atomically on POSIX (no pre-remove gap where a crash/OOM could lose `dst`).
/// On Windows, falls back to remove+rename since std::rename does not overwrite an existing file.
inline bool atomic_replace_file(const std::string& tmp, const std::string& dst) {
#if defined(_WIN32)
    std::remove(dst.c_str());
#endif
    if (std::rename(tmp.c_str(), dst.c_str()) == 0) return true;
    std::remove(tmp.c_str());
    return false;
}

}  // namespace hy4
