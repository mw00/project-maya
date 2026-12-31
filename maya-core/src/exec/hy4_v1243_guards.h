// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// hy4_v1243_guards.h - Standalone v1.2.43 Hy4.1-Flash runtime guards & policies:
//   - #1328 persistent route/memo file validation & atomic write helpers
//     (hy4-prompt-route.txt, hy4-cpu-lane.txt, hy4-gpu-fetch.txt)
//   - be0779b1 skip_xf32 / skip_xa32 guards on 2-GPU helper split & non-quantized inputs
//   - Batched multi-slot --parallel graph capture eligibility predicate
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace maya::hy4 {

inline constexpr int64_t kRoutePersistMaxCtx = 131072;  // refuse route persistence from >=128K stress runs
inline constexpr int     kRouteMinTimedChunk = 256;     // refuse timing tiny partial prompt chunks

// Guard 1 (#1328): chunk size must be >= min(Tc, 256) to avoid launch/sync inflation poisoning.
bool prompt_route_chunk_eligible(int T, int Tc);

// Guard 2 (#1328): refuse persisting route files from >=128K context or active KV-streaming runs.
bool route_persist_ctx_safe(int64_t max_ctx, bool kv_streaming_active);

// Guard 3 (#1328): validate CPU-lane us/expert-token and per-GPU streaming us/MB against physical bounds & probes.
bool prompt_route_rates_sane(double lane_us,
                             const std::vector<double> &str_us,
                             const std::vector<int> &layers,
                             const std::vector<double> &h2d_gbs,
                             double probe_lane_us = 0.0);

// Guard 4 (#1328): validate 4-bit expert copy trial timings (hy4-cpu-lane.txt).
bool q4x_memo_sane(double us_with, double us_without, double probe_lane_us = 0.0);

// Guard 5 (#1328): validate GPU-fetch memo (refuses partial-RAM-layer runs that would poison fetch_key).
bool fetch_memo_sane(int copied_layers, int total_lane_layers, double ms_lane, double ms_gpu, double ms_mix);

// Unique per-process temporary path beside `dst` so concurrent writers never collide on ".new".
std::string route_temp_path(const std::string &dst);

// Cross-platform atomic write of a route memo file (writes unique temp file then renames/replaces).
bool atomic_write_route_file(const std::string &dst, const std::string &content);

// Guard 6 (be0779b1): skip writing FP32 cur (`gp.xf`) in hc_post_pre_prompt ONLY when:
//   - NOT running helper split (!hs_on && !hs_peer) so mid-length prompts (64 <= T < 512) never read stale gp.xf
//   - router weight is BF16 (consumes cur_f16)
//   - rdown, sh_gate, and sh_up are all quantized (non-FP32/BF16-only consumers)
struct SkipXf32Input {
    bool hs_on            = false;
    bool hs_peer          = false;
    bool router_is_bf16   = false;
    bool rdown_quantized  = false;
    bool sh_gate_quantized = false;
    bool sh_up_quantized  = false;
};
bool allow_skip_xf32(const SkipXf32Input &in);

// Guard 7 (be0779b1): skip writing FP32 attention input (`gp.xa`) ONLY when q_a, kv_a, and gate are all quantized.
struct SkipXa32Input {
    bool q_a_quantized  = false;
    bool kv_a_quantized = false;
    bool gate_quantized = false;
};
bool allow_skip_xa32(const SkipXa32Input &in);

// Batched multi-slot --parallel graph capture eligibility (solo GPU or 2-GPU split, bounded batch).
bool allow_parallel_batch_graph(int n_slots, int n_gpus, bool all_slots_resident_kv, bool has_cpu_lane_fallback);

}  // namespace maya::hy4
