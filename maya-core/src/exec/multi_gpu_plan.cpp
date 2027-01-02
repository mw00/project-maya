// Spec: docs/maya-core/spec/modules.md
// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// multi_gpu_plan.cpp - heterogeneous and homogeneous multi-GPU layer-split,
// live asymmetric Lead+Helper split, and DS4 MAYA_DS4_RHELPER_TP planner.
#include "multi_gpu_plan.h"

#include "q4_dev_tiers.h"
#include "q4_os.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace maya::exec {
namespace {

uint64_t range_bytes_active(const LayerSplitInput &in, uint32_t d, uint32_t first_active, uint32_t last_active,
                            uint32_t lo, uint32_t hi, bool lm_head_on_first = false) {
    if (lo >= hi) return 0ull;
    uint64_t total = 0ull;
    if (d == first_active) {
        total += in.embed_bytes;
        if (lm_head_on_first) total += in.head_bytes;
    }
    if (!lm_head_on_first && d == last_active) total += in.head_bytes;
    for (uint32_t il = lo; il < hi && il < in.layer_bytes.size(); ++il) {
        total += in.layer_bytes[il];
    }
    return total;
}

std::pair<uint32_t, uint32_t> active_span_bounds(const std::vector<uint32_t> &counts) {
    const uint32_t n = static_cast<uint32_t>(counts.size());
    uint32_t first = n;
    uint32_t last  = 0u;
    for (uint32_t i = 0u; i < n; ++i) {
        if (counts[i] > 0u) {
            if (first == n) first = i;
            last = i;
        }
    }
    if (first == n) return {0u, n > 0u ? (n - 1u) : 0u};
    return {first, last};
}

// Group atomic layer runs (layers with atomic_with_prev[il] != 0 stay fused with il-1).
struct LayerGroup {
    uint32_t begin = 0;
    uint32_t end   = 0;
    uint64_t bytes = 0;
};

std::vector<LayerGroup> build_groups(const LayerSplitInput &in) {
    std::vector<LayerGroup> gs;
    for (uint32_t il = 0; il < in.n_layer; ++il) {
        const uint64_t lb = (il < in.layer_bytes.size()) ? in.layer_bytes[il] : 0ull;
        const bool fuse   = (il > 0 && il < in.atomic_with_prev.size() && in.atomic_with_prev[il] != 0u);
        if (fuse && !gs.empty()) {
            gs.back().end = il + 1u;
            gs.back().bytes += lb;
        } else {
            gs.push_back(LayerGroup{il, il + 1u, lb});
        }
    }
    return gs;
}

std::vector<uint32_t> resolve_manual_counts(const std::vector<int> &vals, uint32_t n_dev, uint32_t n_layer) {
    std::vector<uint32_t> out(n_dev, 0u);
    if (vals.size() == 1u && n_dev == 2u) {
        const int cut = vals[0];
        if (cut <= 0 || static_cast<uint32_t>(cut) >= n_layer) {
            throw std::invalid_argument("multi-gpu: --layer-split boundary out of range");
        }
        out[0] = static_cast<uint32_t>(cut);
        out[1] = n_layer - out[0];
        return out;
    }
    if (vals.size() != n_dev) {
        throw std::invalid_argument("multi-gpu: --layer-split count mismatch with device count");
    }
    uint64_t sum = 0;
    for (uint32_t d = 0; d < n_dev; ++d) {
        if (vals[d] < 0) throw std::invalid_argument("multi-gpu: negative --layer-split count");
        out[d] = static_cast<uint32_t>(vals[d]);
        sum += out[d];
    }
    if (sum != n_layer) {
        throw std::invalid_argument("multi-gpu: --layer-split counts must sum to n_layer");
    }
    return out;
}

}  // namespace

void validate_repeated_core_max_layers(const LayerSplitInput &in) {
    if (in.loop_count <= 1u || in.loop_core_end <= in.loop_core_start) {
        return;
    }
    const uint32_t core_span = in.loop_core_end - in.loop_core_start;
    const uint64_t min_visits64 =
        static_cast<uint64_t>(in.loop_core_start) + static_cast<uint64_t>(in.loop_count) * core_span;
    const uint32_t min_visits =
        (min_visits64 > UINT32_MAX) ? UINT32_MAX : static_cast<uint32_t>(min_visits64);
    const uint32_t logical_visits =
        (in.total_logical_visits > 0u) ? std::max(in.total_logical_visits, min_visits)
                                       : std::max(in.n_layer, min_visits);
    if (in.max_layers > 0u && (logical_visits > in.max_layers || in.n_layer > in.max_layers)) {
        throw std::invalid_argument(
            "multi-gpu: max_layers=" + std::to_string(in.max_layers) +
            " truncates repeated-core schedule (" + std::to_string(logical_visits) +
            " logical visits across loop_count=" + std::to_string(in.loop_count) + " over [" +
            std::to_string(in.loop_core_start) + "," + std::to_string(in.loop_core_end) +
            ")); uncapped max_layers=0 or max_layers>=" + std::to_string(logical_visits) + " required");
    }
}

bool supports_weighted_asymmetric_tp(const std::string &module_id) {
    // P1-01: Keep asymmetric/weighted TP disabled for all plug-in routes until a full
    // shared-group-boundary Q/KV/expert hand-off exists across upload, forward, and reduction.
    if (module_id == "ik2" || module_id == "nemochonk" || module_id == "glm53" ||
        module_id == "ds4" || module_id == "hy4") {
        return false;
    }
    return module_id.empty() || module_id == "qwen4moe";
}

bool is_plan_execution_verified(const MultiGpuPlan &plan) noexcept {
    return plan.execution_verified && !plan.is_incomplete_geometry_estimate;
}

DeviceBudget make_device_budget(const q4_dev_info &di, uint64_t vram_reserve) {
    const q4::os::memory_info mi = q4::os::query_memory();
    const q4_mem_knobs knobs     = q4_mem_knobs_env();
    // Keep extra scratch/KV/driver margin on discrete cards so ExpertPool/TP stay within VRAM.
    const uint64_t extra_margin = (1024ull << 20);
    const uint64_t reserve      = vram_reserve + extra_margin;
    const uint64_t usable       = q4_dev_usable(di, reserve, mi, knobs.cap_for(di.index));

    const double bw  = di.measured_bw_gbps > 0.0
                           ? di.measured_bw_gbps
                           : (di.caps.mem_bw_gbps > 0 ? static_cast<double>(di.caps.mem_bw_gbps) : 100.0);
    const double cu  = static_cast<double>(std::max(1, di.caps.hw_n_cu > 0 ? di.caps.hw_n_cu : di.n_cu));
    const double clk = di.clock_khz > 0 ? static_cast<double>(di.clock_khz) : 2000000.0;

    DeviceBudget b{};
    b.device_index = di.index;
    b.usable_vram  = usable;
    b.bw_gbps      = bw;
    b.speed_score  = bw * std::pow(cu * clk, 0.25);
    b.integrated   = di.integrated;
    b.n_cu         = static_cast<int>(cu);
    b.arch         = di.arch;
    b.name         = di.name;
    b.vram_known   = (di.mem_total > 0ull);
    return b;
}

int parse_ds4_rhelper_tp_env(const char *val, bool *invalid_out) {
    if (invalid_out) *invalid_out = false;
    if (!val || !val[0]) return 0;
    std::string s(val);
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.empty()) return 0;
    std::string lo = s;
    for (char &c : lo) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (lo == "0" || lo == "off" || lo == "false" || lo == "no") return 0;
    if (lo == "1" || lo == "auto" || lo == "on" || lo == "true" || lo == "yes") return 1;
    char *end = nullptr;
    const long v = std::strtol(s.c_str(), &end, 10);
    if (end && *end == '\0' && v >= 2 && v <= 8) {
        return static_cast<int>(v);
    }
    if (invalid_out) *invalid_out = true;
    return 0;
}

namespace {

bool helpers_homogeneous(const DeviceBudget &a, const DeviceBudget &b) {
    if (a.integrated != b.integrated) return false;
    if (!a.arch.empty() && !b.arch.empty() && a.arch != b.arch) return false;
    const double bw_lo = std::min(std::max(1.0, a.bw_gbps), std::max(1.0, b.bw_gbps));
    const double bw_hi = std::max(std::max(1.0, a.bw_gbps), std::max(1.0, b.bw_gbps));
    if (bw_hi > 1.25 * bw_lo) return false;
    const double spd_lo = std::min(std::max(1e-6, a.speed_score), std::max(1e-6, b.speed_score));
    const double spd_hi = std::max(std::max(1e-6, a.speed_score), std::max(1e-6, b.speed_score));
    if (spd_hi > 1.25 * spd_lo) return false;
    const uint64_t vr_lo = std::min(a.usable_vram, b.usable_vram);
    const uint64_t vr_hi = std::max(a.usable_vram, b.usable_vram);
    if (has_known_vram(a) && has_known_vram(b)) {
        if (vr_hi > 0ull && vr_lo * 100ull < vr_hi * 70ull) return false;
    } else if (has_known_vram(a) != has_known_vram(b)) {
        return false;
    }
    return true;
}

double effective_lead_helper_weight(const DeviceBudget &d, uint64_t vram_for_layers) {
    const double bw  = d.bw_gbps > 0.0 ? d.bw_gbps : std::max(1.0, d.speed_score);
    const double cu  = static_cast<double>(std::max(1, d.n_cu));
    const double vgb = vram_for_layers > 0ull
                           ? std::max(0.25, static_cast<double>(vram_for_layers) / (1024.0 * 1024.0 * 1024.0))
                           : 16.0;
    return bw * std::pow(cu, 0.25) * std::sqrt(vgb);
}

int select_lead_rank(const std::vector<DeviceBudget> &devs) {
    int lead_rank = 0;
    double best_lead_score = -1.0;
    for (size_t d = 0u; d < devs.size(); ++d) {
        const uint64_t eff_vram = has_known_vram(devs[d]) ? devs[d].usable_vram : (16ull << 30);
        const double sc = effective_lead_helper_weight(devs[d], eff_vram) * (devs[d].integrated ? 0.5 : 1.0);
        if (sc > best_lead_score) {
            best_lead_score = sc;
            lead_rank       = static_cast<int>(d);
        }
    }
    return lead_rank;
}

}  // namespace

Ds4HelperTpPlan plan_ds4_rhelper_tp(const std::vector<DeviceBudget> &devs, int lead_rank, int env_mode_override) {
    Ds4HelperTpPlan out{};
    bool invalid_env = false;
    int mode = 0;
    if (env_mode_override >= 0) {
        if (env_mode_override > 8) {
            invalid_env = true;
            mode = 0;
        } else {
            mode = env_mode_override;
        }
    } else {
        mode = parse_ds4_rhelper_tp_env(std::getenv("MAYA_DS4_RHELPER_TP"), &invalid_env);
    }
    out.requested_mode = mode;

    if (invalid_env) {
        out.fallback = true;
        out.reason   = "fallback(invalid_env)";
        return out;
    }
    if (mode == 0) {
        out.reason = "off";
        return out;
    }
    if (devs.size() < 2u || lead_rank < 0 || static_cast<size_t>(lead_rank) >= devs.size()) {
        out.fallback = true;
        out.reason   = "fallback(no_helpers)";
        return out;
    }

    // Collect candidate helper indices (everything except lead_rank).
    std::vector<int> helpers;
    helpers.reserve(devs.size() - 1u);
    for (size_t i = 0; i < devs.size(); ++i) {
        if (static_cast<int>(i) != lead_rank) helpers.push_back(static_cast<int>(i));
    }

    // Find the largest homogeneous helper subgroup (ties broken by highest aggregate BW, then lowest device index).
    std::vector<int> best_group;
    double best_bw_sum = -1.0;
    for (size_t i = 0; i < helpers.size(); ++i) {
        std::vector<int> grp;
        double bw_sum = 0.0;
        const DeviceBudget &anchor = devs[static_cast<size_t>(helpers[i])];
        for (int h : helpers) {
            if (helpers_homogeneous(anchor, devs[static_cast<size_t>(h)])) {
                grp.push_back(h);
                bw_sum += std::max(1.0, devs[static_cast<size_t>(h)].bw_gbps);
            }
        }
        if (grp.size() > best_group.size() || (grp.size() == best_group.size() && bw_sum > best_bw_sum)) {
            best_group  = std::move(grp);
            best_bw_sum = bw_sum;
        }
    }

    const size_t n_homog = std::min<size_t>(best_group.size(), 8u);
    if (mode == 1) {
        if (n_homog < 2u) {
            out.fallback = true;
            out.reason   = "fallback(auto_need>=2,have=" + std::to_string(n_homog) + ")";
            return out;
        }
        out.tp_degree = static_cast<uint32_t>(n_homog);
        out.helper_tp_ranks.assign(best_group.begin(), best_group.begin() + static_cast<std::ptrdiff_t>(n_homog));
        const std::string &arch = devs[static_cast<size_t>(out.helper_tp_ranks[0])].arch;
        out.reason = "auto(tp=" + std::to_string(out.tp_degree) + (arch.empty() ? "" : ("," + arch)) + ")";
        return out;
    }

    // Explicit degree 2..8: deterministic fail-closed fallback if fewer homogeneous helpers exist.
    const size_t want = static_cast<size_t>(mode);
    if (n_homog < want) {
        out.fallback = true;
        out.reason   = "fallback(need=" + std::to_string(want) + ",have=" + std::to_string(n_homog) + ")";
        return out;
    }
    out.tp_degree = static_cast<uint32_t>(want);
    out.helper_tp_ranks.assign(best_group.begin(), best_group.begin() + static_cast<std::ptrdiff_t>(want));
    const std::string &arch = devs[static_cast<size_t>(out.helper_tp_ranks[0])].arch;
    out.reason = "explicit(tp=" + std::to_string(out.tp_degree) + (arch.empty() ? "" : ("," + arch)) + ")";
    return out;
}

LayerSplitPlan plan_layer_split(const std::vector<DeviceBudget> &devs, const LayerSplitInput &in) {
    if (devs.empty()) throw std::invalid_argument("multi-gpu: no devices provided");
    if (in.n_layer == 0) throw std::invalid_argument("multi-gpu: n_layer must be positive");
    validate_repeated_core_max_layers(in);

    const uint32_t n_dev = static_cast<uint32_t>(devs.size());
    LayerSplitPlan plan{};
    plan.tp.devices = n_dev;
    plan.tp.total   = in.n_layer;
    plan.tp.shards.resize(n_dev);

    auto is_atomic_boundary = [&](uint32_t cur) -> bool {
        return cur > 0u && cur < in.n_layer && cur < in.atomic_with_prev.size() && in.atomic_with_prev[cur] != 0u;
    };

    auto finalize_plan = [&](const std::vector<uint32_t> &counts) -> LayerSplitPlan {
        const auto [first_active, last_active] = active_span_bounds(counts);
        uint32_t cur = 0;
        plan.stage_ranks.resize(n_dev);
        plan.stage_bytes.assign(n_dev, 0ull);
        plan.fits_vram.assign(n_dev, true);
        std::string note;
        for (uint32_t d = 0; d < n_dev; ++d) {
            const uint32_t lo = cur;
            const uint32_t hi = cur + counts[d];
            if (lo > 0u && lo < in.n_layer && is_atomic_boundary(lo)) {
                throw std::invalid_argument("multi-gpu: layer split cuts across atomic layer group");
            }
            cur = hi;
            plan.stage_ranks[d] = static_cast<int>(d);
            plan.tp.shards[d]   = maya::multigpu::tp_shard{d, lo, hi};
            plan.stage_bytes[d] = range_bytes_active(in, d, first_active, last_active, lo, hi);
            plan.fits_vram[d]   = (counts[d] == 0u) || !has_known_vram(devs[d]) ||
                                  (plan.stage_bytes[d] <= devs[d].usable_vram);
            if (d > 0) note += ", ";
            char buf[128];
            std::snprintf(buf, sizeof buf, "gpu%d:%uL(%.1fGiB/%.1fGiB,%.0fGB/s)", devs[d].device_index, counts[d],
                          static_cast<double>(plan.stage_bytes[d]) / (1024.0 * 1024.0 * 1024.0),
                          static_cast<double>(devs[d].usable_vram) / (1024.0 * 1024.0 * 1024.0), devs[d].bw_gbps);
            note += buf;
        }
        const std::string err = plan.tp.check();
        if (!err.empty()) throw std::runtime_error("multi-gpu: invalid layer split: " + err);
        plan.summary = std::move(note);
        return plan;
    };

    if (n_dev == 1u) {
        return finalize_plan({in.n_layer});
    }

    if (!in.manual_counts.empty()) {
        std::vector<uint32_t> cnt = resolve_manual_counts(in.manual_counts, n_dev, in.n_layer);
        // P0-05: move any manual cut across ALL consecutive atomic_with_prev boundaries to a
        // legal group boundary, or reject if no legal interior boundary exists without splitting
        // an atomic repeated core.
        std::vector<uint32_t> cuts(n_dev + 1u, 0u);
        for (uint32_t d = 0; d < n_dev; ++d) {
            cuts[d + 1u] = cuts[d] + cnt[d];
        }
        for (uint32_t d = 1u; d < n_dev; ++d) {
            if (!is_atomic_boundary(cuts[d])) continue;
            uint32_t g_lo = cuts[d];
            while (g_lo > 0u && is_atomic_boundary(g_lo)) --g_lo;
            uint32_t g_hi = cuts[d];
            while (g_hi < in.n_layer && is_atomic_boundary(g_hi)) ++g_hi;

            const bool need_left  = (cnt[d - 1u] > 0u);
            const bool need_right = (cnt[d] > 0u);
            const bool lo_ok = (g_lo >= cuts[d - 1u]) && (!need_left || g_lo > cuts[d - 1u]) &&
                               (g_lo <= cuts[d + 1u]) && (!need_right || g_lo < cuts[d + 1u]) &&
                               !is_atomic_boundary(g_lo);
            const bool hi_ok = (g_hi >= cuts[d - 1u]) && (!need_left || g_hi > cuts[d - 1u]) &&
                               (g_hi <= cuts[d + 1u]) && (!need_right || g_hi < cuts[d + 1u]) &&
                               !is_atomic_boundary(g_hi);
            if (!lo_ok && !hi_ok) {
                throw std::invalid_argument(
                    "multi-gpu: --layer-split cannot place cut without splitting atomic layer group");
            }
            if (lo_ok && hi_ok) {
                const uint32_t dist_lo = cuts[d] - g_lo;
                const uint32_t dist_hi = g_hi - cuts[d];
                cuts[d] = (dist_lo < dist_hi) ? g_lo : g_hi;
            } else {
                cuts[d] = lo_ok ? g_lo : g_hi;
            }
        }
        for (uint32_t d = 0; d < n_dev; ++d) {
            cnt[d] = cuts[d + 1u] - cuts[d];
        }
        return finalize_plan(cnt);
    }

    // Build atomic layer groups so paired layers never split across devices.
    const std::vector<LayerGroup> groups = build_groups(in);
    const uint32_t n_grp                 = static_cast<uint32_t>(groups.size());

    auto groups_to_layer_counts = [&](const std::vector<uint32_t> &gcnt) -> std::vector<uint32_t> {
        std::vector<uint32_t> lcnt(n_dev, 0u);
        uint32_t gi = 0;
        for (uint32_t d = 0; d < n_dev; ++d) {
            uint32_t layers = 0;
            for (uint32_t k = 0; k < gcnt[d] && gi < n_grp; ++k, ++gi) {
                layers += (groups[gi].end - groups[gi].begin);
            }
            lcnt[d] = layers;
        }
        return lcnt;
    };

    auto stage_need_for = [&](const std::vector<uint32_t> &gcnt, uint32_t d) -> uint64_t {
        if (gcnt[d] == 0u) return 0ull;
        const auto [first_active, last_active] = active_span_bounds(gcnt);
        uint32_t gi = 0;
        for (uint32_t k = 0; k < d; ++k) gi += gcnt[k];
        uint64_t total = 0;
        if (d == first_active) total += in.embed_bytes;
        if (d == last_active) total += in.head_bytes;
        for (uint32_t k = 0; k < gcnt[d] && gi + k < n_grp; ++k) total += groups[gi + k].bytes;
        return total;
    };

    // Determine whether devices are homogeneous (similar speed & VRAM, e.g. 3x homogeneous discrete GPUs).
    double   min_spd = devs[0].speed_score, max_spd = devs[0].speed_score;
    uint64_t min_vram = UINT64_MAX, max_vram = 0ull;
    bool     all_vram_known = true;
    bool     any_integrated = false, any_discrete = false;
    for (const auto &d : devs) {
        min_spd = std::min(min_spd, std::max(1e-6, d.speed_score));
        max_spd = std::max(max_spd, std::max(1e-6, d.speed_score));
        any_integrated = any_integrated || d.integrated;
        any_discrete   = any_discrete || !d.integrated;
        if (has_known_vram(d)) {
            min_vram = std::min(min_vram, d.usable_vram);
            max_vram = std::max(max_vram, d.usable_vram);
        } else {
            all_vram_known = false;
        }
    }
    const bool homogeneous     = (!any_integrated || !any_discrete) && (max_spd <= 1.15 * min_spd);
    const bool vram_unbalanced = all_vram_known && max_vram > 0ull && (min_vram * 100ull < max_vram * 90ull);

    std::vector<uint32_t> gcnt(n_dev, 0u);
    if (homogeneous) {
        const maya::multigpu::tp_plan base = maya::multigpu::plan_uneven_tp(n_dev, n_grp);
        for (uint32_t d = 0; d < n_dev; ++d) {
            gcnt[d] = static_cast<uint32_t>(base.shards[d].count());
        }
    } else {
        // Speed-weighted initial allocation across atomic layer groups.
        double spd_sum = 0.0;
        for (const auto &d : devs) spd_sum += std::max(1e-6, d.speed_score);
        std::vector<double> rem(n_dev, 0.0);
        uint32_t assigned = 0;
        for (uint32_t d = 0; d < n_dev; ++d) {
            const double exact = static_cast<double>(n_grp) * std::max(1e-6, devs[d].speed_score) / spd_sum;
            gcnt[d] = static_cast<uint32_t>(std::floor(exact));
            rem[d]  = exact - static_cast<double>(gcnt[d]);
            assigned += gcnt[d];
        }
        while (assigned < n_grp) {
            uint32_t best = 0;
            for (uint32_t d = 1; d < n_dev; ++d) {
                if (rem[d] > rem[best]) best = d;
            }
            ++gcnt[best];
            rem[best] = -1.0;
            ++assigned;
        }
    }

    // Compute a conservative runtime-safe weight ceiling per GPU so discrete cards keep
    // comfortable VRAM headroom for KV caches, prefill scratch, StepGraph, and external drafters
    // whenever sibling GPUs have spare VRAM available.
    std::vector<uint64_t> safe_vram(n_dev, 0ull);
    std::vector<bool>     safe_known(n_dev, false);
    for (uint32_t d = 0; d < n_dev; ++d) {
        if (!has_known_vram(devs[d])) {
            safe_vram[d]  = 0ull;
            safe_known[d] = false;
            continue;
        }
        safe_known[d] = true;
        const uint64_t headroom = devs[d].integrated
                                      ? std::min<uint64_t>(1024ull << 20, devs[d].usable_vram / 8u)
                                      : std::max<uint64_t>(2560ull << 20, devs[d].usable_vram / 6u);
        safe_vram[d] = (devs[d].usable_vram > headroom) ? (devs[d].usable_vram - headroom) : devs[d].usable_vram;
    }

    // Cap any device whose assigned bytes exceed usable_vram by shifting groups to another
    // device with VRAM headroom (or, if total weights slightly exceed aggregate usable VRAM,
    // strictly reducing aggregate VRAM overflow so no GPU is left with idle VRAM while another
    // spills heavily to CPU RAM).
    auto total_overflow = [&](const std::vector<uint32_t> &cnt) -> uint64_t {
        uint64_t ov = 0;
        for (uint32_t k = 0; k < n_dev; ++k) {
            if (!has_known_vram(devs[k])) continue;
            const uint64_t need = stage_need_for(cnt, k);
            if (need > devs[k].usable_vram) ov += (need - devs[k].usable_vram);
        }
        return ov;
    };
    for (uint32_t iter = 0; iter < n_grp * n_dev; ++iter) {
        int over_d = -1;
        uint64_t max_over = 0;
        for (uint32_t d = 0; d < n_dev; ++d) {
            if (gcnt[d] == 0 || !has_known_vram(devs[d])) continue;
            const uint64_t need = stage_need_for(gcnt, d);
            if (need > devs[d].usable_vram && (need - devs[d].usable_vram) > max_over) {
                max_over = need - devs[d].usable_vram;
                over_d   = static_cast<int>(d);
            }
        }
        if (over_d < 0) break;

        const uint64_t cur_ov = total_overflow(gcnt);
        int recv_d = -1;
        uint64_t best_ov = cur_ov;
        double best_spd = -1.0;
        bool best_clean = false;
        for (uint32_t d2 = 0; d2 < n_dev; ++d2) {
            if (static_cast<int>(d2) == over_d) continue;
            std::vector<uint32_t> cand = gcnt;
            --cand[static_cast<size_t>(over_d)];
            ++cand[d2];
            const uint64_t cand_ov = total_overflow(cand);
            const bool d2_fits = !has_known_vram(devs[d2]) || (stage_need_for(cand, d2) <= devs[d2].usable_vram);
            bool no_new_over = true;
            for (uint32_t k = 0; k < n_dev; ++k) {
                if (static_cast<int>(k) == over_d || !has_known_vram(devs[k])) continue;
                if (stage_need_for(gcnt, k) <= devs[k].usable_vram &&
                    stage_need_for(cand, k) > devs[k].usable_vram) {
                    no_new_over = false;
                    break;
                }
            }
            const bool clean_move = d2_fits && no_new_over;
            if (!clean_move && cand_ov >= cur_ov) continue;
            if (clean_move && !best_clean) {
                best_clean = true;
                best_ov    = cand_ov;
                best_spd   = devs[d2].speed_score;
                recv_d     = static_cast<int>(d2);
            } else if (clean_move == best_clean) {
                if (cand_ov < best_ov || (cand_ov == best_ov && devs[d2].speed_score > best_spd)) {
                    best_ov  = cand_ov;
                    best_spd = devs[d2].speed_score;
                    recv_d   = static_cast<int>(d2);
                }
            }
        }
        if (recv_d < 0) break;
        --gcnt[static_cast<size_t>(over_d)];
        ++gcnt[static_cast<size_t>(recv_d)];
    }

    // Relieve any device that exceeds its runtime-safe weight ceiling (safe_vram) when another
    // device still fits comfortably within its own safe_vram, preventing hot-GPU expert spills
    // during p512+ prefill and KV cache growth while sibling GPUs sit under-utilized.
    if (!homogeneous || vram_unbalanced) {
        for (uint32_t iter = 0; iter < n_grp * n_dev; ++iter) {
            int tight_d = -1;
            uint64_t max_excess = 0;
            for (uint32_t d = 0; d < n_dev; ++d) {
                if (gcnt[d] <= 1u || !safe_known[d]) continue;
                const uint64_t need = stage_need_for(gcnt, d);
                if (need > safe_vram[d] && (need - safe_vram[d]) > max_excess) {
                    max_excess = need - safe_vram[d];
                    tight_d    = static_cast<int>(d);
                }
            }
            if (tight_d < 0) break;

            int recv_d = -1;
            uint64_t best_free = 0;
            for (uint32_t d2 = 0; d2 < n_dev; ++d2) {
                if (static_cast<int>(d2) == tight_d) continue;
                std::vector<uint32_t> cand = gcnt;
                --cand[static_cast<size_t>(tight_d)];
                ++cand[d2];
                bool ok = true;
                for (uint32_t k = 0; k < n_dev; ++k) {
                    if (static_cast<int>(k) == tight_d) continue;
                    if (safe_known[k] && stage_need_for(cand, k) > safe_vram[k]) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) continue;
                const uint64_t cand_need = stage_need_for(cand, d2);
                const uint64_t free_after =
                    !safe_known[d2] ? std::numeric_limits<uint64_t>::max()
                                    : ((safe_vram[d2] > cand_need) ? (safe_vram[d2] - cand_need) : 0ull);
                if (recv_d < 0 || free_after > best_free) {
                    recv_d    = static_cast<int>(d2);
                    best_free = free_after;
                }
            }
            if (recv_d < 0) break;
            --gcnt[static_cast<size_t>(tight_d)];
            ++gcnt[static_cast<size_t>(recv_d)];
        }
    }

    // Conversely, if a slower device has layers and a faster device still has comfortable
    // VRAM headroom below safe_vram, pull groups onto the faster device while keeping it
    // 100% VRAM-resident with zero CPU RAM spill.
    if (!homogeneous) {
        for (uint32_t iter = 0; iter < n_grp; ++iter) {
            bool moved = false;
            for (uint32_t fast = 0; fast < n_dev; ++fast) {
                const uint64_t pull_cap = safe_vram[fast];
                for (uint32_t slow = 0; slow < n_dev; ++slow) {
                    if (fast == slow || devs[fast].speed_score <= 1.25 * devs[slow].speed_score) continue;
                    if (gcnt[slow] <= 1u) continue;
                    std::vector<uint32_t> cand = gcnt;
                    --cand[slow];
                    ++cand[fast];
                    if (!safe_known[fast] || stage_need_for(cand, fast) <= pull_cap) {
                        gcnt  = std::move(cand);
                        moved = true;
                        break;
                    }
                }
                if (moved) break;
            }
            if (!moved) break;
        }
    }

    return finalize_plan(groups_to_layer_counts(gcnt));
}

const char *topology_name(MultiGpuTopology t) {
    switch (t) {
        case MultiGpuTopology::Single: return "single";
        case MultiGpuTopology::Pipeline: return "pipeline";
        case MultiGpuTopology::TensorParallel: return "tp";
        case MultiGpuTopology::LeadHelper: return "lead-helper";
    }
    return "unknown";
}

LeadHelperPlan plan_lead_helper_split(const std::vector<DeviceBudget> &devs, const LayerSplitInput &in,
                                      const std::string &module_id, int ds4_rhelper_tp_override,
                                      bool allow_lm_head_on_lead) {
    if (devs.empty()) throw std::invalid_argument("multi-gpu: no devices provided");
    if (in.n_layer == 0u) throw std::invalid_argument("multi-gpu: n_layer must be positive");
    validate_repeated_core_max_layers(in);

    LeadHelperPlan out{};
    const uint32_t n_dev = static_cast<uint32_t>(devs.size());
    if (n_dev == 1u) {
        out.active          = false;
        out.lead_rank       = 0;
        out.stage_order     = {0};
        out.lm_head_on_lead = false;
        out.layer_plan      = plan_layer_split(devs, in);
        out.summary         = out.layer_plan.summary;
        return out;
    }

    // Manual --layer-split counts always preserve exact user-specified device ordering.
    if (!in.manual_counts.empty()) {
        out.active      = false;
        out.lead_rank   = 0;
        out.stage_order.resize(n_dev);
        for (uint32_t d = 0; d < n_dev; ++d) out.stage_order[d] = static_cast<int>(d);
        for (uint32_t d = 1; d < n_dev; ++d) out.helper_ranks.push_back(static_cast<int>(d));
        out.layer_plan = plan_layer_split(devs, in);
        out.summary    = out.layer_plan.summary;
        return out;
    }

    // Identify Lead GPU (highest effective VRAM+BW+CU score; ties keep lowest index) and
    // test whether the rig is heterogeneous (e.g. mixed discrete GPUs or APU+discrete).
    const int lead_rank = select_lead_rank(devs);
    double min_bw = devs[0].bw_gbps, max_bw = devs[0].bw_gbps;
    double min_spd = devs[0].speed_score, max_spd = devs[0].speed_score;
    uint64_t min_vram = devs[0].usable_vram, max_vram = devs[0].usable_vram;
    bool any_integrated = false, any_discrete = false;
    bool arch_differs = false;

    for (uint32_t d = 0; d < n_dev; ++d) {
        min_bw   = std::min(min_bw, std::max(1.0, devs[d].bw_gbps));
        max_bw   = std::max(max_bw, std::max(1.0, devs[d].bw_gbps));
        min_spd  = std::min(min_spd, std::max(1e-6, devs[d].speed_score));
        max_spd  = std::max(max_spd, std::max(1e-6, devs[d].speed_score));
        min_vram = std::min(min_vram, devs[d].usable_vram);
        max_vram = std::max(max_vram, devs[d].usable_vram);
        any_integrated = any_integrated || devs[d].integrated;
        any_discrete   = any_discrete || !devs[d].integrated;
        if (!devs[0].arch.empty() && !devs[d].arch.empty() && devs[0].arch != devs[d].arch) {
            arch_differs = true;
        }
    }

    const bool is_heterogeneous =
        (any_integrated && any_discrete) || arch_differs || (max_bw > 1.25 * min_bw) ||
        (max_spd > 1.25 * min_spd) || (max_vram > 0ull && min_vram * 100ull < max_vram * 80ull);

    out.lead_rank = lead_rank;
    for (uint32_t d = 0; d < n_dev; ++d) {
        if (static_cast<int>(d) != lead_rank) out.helper_ranks.push_back(static_cast<int>(d));
    }

    // Resolve DS4 MAYA_DS4_RHELPER_TP routing when module_id == "ds4".
    const bool is_ds4 = (module_id == "ds4");
    if (is_ds4) {
        out.ds4_rhelper_tp = plan_ds4_rhelper_tp(devs, lead_rank, ds4_rhelper_tp_override);
    }

    const bool rhelper_tp_active = (is_ds4 && out.ds4_rhelper_tp.tp_degree >= 2u);
    if (!is_heterogeneous && !rhelper_tp_active) {
        // Homogeneous multi-GPU (e.g. 3x homogeneous discrete GPUs) without DS4 helper TP -> balanced even split.
        out.active          = false;
        out.lm_head_on_lead = false;
        out.stage_order.resize(n_dev);
        for (uint32_t d = 0; d < n_dev; ++d) out.stage_order[d] = static_cast<int>(d);
        out.layer_plan = plan_layer_split(devs, in);
        out.summary    = out.layer_plan.summary;
        return out;
    }

    // Build stage list: Stage 0 = Lead; Stages 1.. = Helpers (or collapsed DS4 Helper TP subgroup).
    out.active = true;
    std::vector<DeviceBudget> stage_budgets;
    out.stage_order.clear();
    out.stage_order.push_back(lead_rank);
    stage_budgets.push_back(devs[static_cast<size_t>(lead_rank)]);

    if (rhelper_tp_active) {
        // Stage 1 is the homogeneous Helper TP subgroup rooted at helper_tp_ranks[0].
        // Sharded MoE experts multiply aggregate VRAM and memory bandwidth by tp_degree.
        const auto &tp_ranks = out.ds4_rhelper_tp.helper_tp_ranks;
        uint64_t min_h_vram  = devs[static_cast<size_t>(tp_ranks[0])].usable_vram;
        double   sum_h_bw    = 0.0;
        int      sum_h_cu    = 0;
        for (int hr : tp_ranks) {
            const auto &db = devs[static_cast<size_t>(hr)];
            if (db.usable_vram < min_h_vram) min_h_vram = db.usable_vram;
            sum_h_bw += std::max(1.0, db.bw_gbps);
            sum_h_cu += std::max(1, db.n_cu);
        }
        DeviceBudget tp_stage = devs[static_cast<size_t>(tp_ranks[0])];
        bool all_h_known      = true;
        for (int hr : tp_ranks) {
            if (!has_known_vram(devs[static_cast<size_t>(hr)])) all_h_known = false;
        }
        tp_stage.usable_vram = min_h_vram * static_cast<uint64_t>(tp_ranks.size());
        tp_stage.vram_known  = all_h_known;
        tp_stage.bw_gbps     = sum_h_bw;
        tp_stage.n_cu        = sum_h_cu;
        tp_stage.speed_score = sum_h_bw * std::pow(static_cast<double>(std::max(1, sum_h_cu)), 0.25);
        out.stage_order.push_back(tp_ranks[0]);
        stage_budgets.push_back(tp_stage);
    } else {
        for (int hr : out.helper_ranks) {
            out.stage_order.push_back(hr);
            stage_budgets.push_back(devs[static_cast<size_t>(hr)]);
        }
    }

    const uint32_t n_stages             = static_cast<uint32_t>(stage_budgets.size());
    const std::vector<LayerGroup> groups = build_groups(in);
    const uint32_t n_grp                = static_cast<uint32_t>(groups.size());

    // Place embeddings + LM head + hot attention/KV on Lead when Lead has headroom for
    // embed_bytes + head_bytes + at least the first atomic layer group.
    const uint64_t g0_bytes   = groups.empty() ? 0ull : groups[0].bytes;
    const uint64_t lead_vram  = stage_budgets[0].usable_vram;
    const bool lead_fits_head =
        !has_known_vram(stage_budgets[0]) || (in.embed_bytes + in.head_bytes + g0_bytes <= lead_vram);
    out.lm_head_on_lead       = allow_lm_head_on_lead && lead_fits_head;

    auto stage_need_for = [&](const std::vector<uint32_t> &gcnt, uint32_t s) -> uint64_t {
        if (gcnt[s] == 0u) return 0ull;
        const auto [first_active, last_active] = active_span_bounds(gcnt);
        uint32_t gi = 0;
        for (uint32_t k = 0; k < s; ++k) gi += gcnt[k];
        uint64_t total = 0;
        if (s == first_active) {
            total += in.embed_bytes;
            if (out.lm_head_on_lead) total += in.head_bytes;
        }
        if (!out.lm_head_on_lead && s == last_active) {
            total += in.head_bytes;
        }
        for (uint32_t k = 0; k < gcnt[s] && gi + k < n_grp; ++k) total += groups[gi + k].bytes;
        return total;
    };

    // Weight layer counts across Lead + Helpers by usable VRAM (net of embed/head) and
    // memory bandwidth (bw_gbps / n_cu).
    std::vector<double> w(n_stages, 1.0);
    double w_sum = 0.0;
    for (uint32_t s = 0; s < n_stages; ++s) {
        uint64_t fixed = 0;
        if (s == 0u) fixed += in.embed_bytes + (out.lm_head_on_lead ? in.head_bytes : 0ull);
        if (!out.lm_head_on_lead && s + 1u == n_stages) fixed += in.head_bytes;
        const uint64_t net_vram = (stage_budgets[s].usable_vram > fixed)
                                      ? (stage_budgets[s].usable_vram - fixed)
                                      : (has_known_vram(stage_budgets[s]) ? (64ull << 20) : 0ull);
        w[s] = effective_lead_helper_weight(stage_budgets[s], net_vram);
        w_sum += w[s];
    }

    std::vector<uint32_t> gcnt(n_stages, 0u);
    std::vector<double> rem(n_stages, 0.0);
    uint32_t assigned = 0;
    for (uint32_t s = 0; s < n_stages; ++s) {
        const double exact = static_cast<double>(n_grp) * w[s] / std::max(1e-9, w_sum);
        gcnt[s]            = static_cast<uint32_t>(std::floor(exact));
        rem[s]             = exact - static_cast<double>(gcnt[s]);
        assigned += gcnt[s];
    }
    while (assigned < n_grp) {
        uint32_t best = 0;
        for (uint32_t s = 1; s < n_stages; ++s) {
            if (rem[s] > rem[best]) best = s;
        }
        ++gcnt[best];
        rem[best] = -1.0;
        ++assigned;
    }

    // Ensure Lead gets at least 1 group and at least 1 helper gets >= 1 group when n_grp >= 2.
    if (n_grp >= 2u) {
        if (gcnt[0] == 0u) {
            uint32_t donor = 1u;
            for (uint32_t s = 2; s < n_stages; ++s) {
                if (gcnt[s] > gcnt[donor]) donor = s;
            }
            if (gcnt[donor] > 1u) {
                --gcnt[donor];
                ++gcnt[0];
            }
        }
        uint32_t helper_groups = 0;
        for (uint32_t s = 1; s < n_stages; ++s) helper_groups += gcnt[s];
        if (helper_groups == 0u && gcnt[0] > 1u) {
            --gcnt[0];
            ++gcnt[1];
        }
    }

    // Enforce VRAM residency caps by shifting overflow groups to the highest-weight stage with room.
    for (uint32_t iter = 0; iter < n_grp * n_stages; ++iter) {
        int over_s = -1;
        for (uint32_t s = 0; s < n_stages; ++s) {
            if (gcnt[s] > 0u && has_known_vram(stage_budgets[s]) &&
                stage_need_for(gcnt, s) > stage_budgets[s].usable_vram) {
                over_s = static_cast<int>(s);
                break;
            }
        }
        if (over_s < 0) break;

        int recv_s = -1;
        double best_w = -1.0;
        for (uint32_t s2 = 0; s2 < n_stages; ++s2) {
            if (static_cast<int>(s2) == over_s) continue;
            std::vector<uint32_t> cand = gcnt;
            --cand[static_cast<size_t>(over_s)];
            ++cand[s2];
            bool ok = true;
            for (uint32_t k = 0; k < n_stages; ++k) {
                if (static_cast<int>(k) == over_s) continue;
                if (has_known_vram(stage_budgets[k]) && stage_need_for(cand, k) > stage_budgets[k].usable_vram) {
                    ok = false;
                    break;
                }
            }
            if (ok && w[s2] > best_w) {
                recv_s = static_cast<int>(s2);
                best_w = w[s2];
            }
        }
        if (recv_s < 0) break;
        --gcnt[static_cast<size_t>(over_s)];
        ++gcnt[static_cast<size_t>(recv_s)];
    }

    // Convert atomic group counts into final contiguous layer shards.
    LayerSplitPlan lp{};
    lp.tp.devices  = n_stages;
    lp.tp.total    = in.n_layer;
    lp.tp.shards.resize(n_stages);
    lp.stage_ranks = out.stage_order;
    lp.stage_bytes.assign(n_stages, 0ull);
    lp.fits_vram.assign(n_stages, true);

    uint32_t cur_layer = 0;
    uint32_t gi        = 0;
    std::string body;
    for (uint32_t s = 0; s < n_stages; ++s) {
        uint32_t layers = 0;
        for (uint32_t k = 0; k < gcnt[s] && gi < n_grp; ++k, ++gi) {
            layers += (groups[gi].end - groups[gi].begin);
        }
        const uint32_t lo = cur_layer;
        const uint32_t hi = cur_layer + layers;
        cur_layer         = hi;
        lp.tp.shards[s]   = maya::multigpu::tp_shard{s, lo, hi};
        lp.stage_bytes[s] = stage_need_for(gcnt, s);
        lp.fits_vram[s]   = (gcnt[s] == 0u) || !has_known_vram(stage_budgets[s]) ||
                            (lp.stage_bytes[s] <= stage_budgets[s].usable_vram);

        if (s > 0u) body += ", ";
        char buf[192];
        if (s == 0u) {
            std::snprintf(buf, sizeof buf, "lead=gpu%d:%uL[%s,%.1fGiB/%.1fGiB,%.0fGB/s]",
                          stage_budgets[s].device_index, layers,
                          out.lm_head_on_lead ? "embed+head+kv" : "embed+kv",
                          static_cast<double>(lp.stage_bytes[s]) / (1024.0 * 1024.0 * 1024.0),
                          static_cast<double>(stage_budgets[s].usable_vram) / (1024.0 * 1024.0 * 1024.0),
                          stage_budgets[s].bw_gbps);
        } else if (rhelper_tp_active && s == 1u) {
            std::string rlist;
            for (size_t i = 0; i < out.ds4_rhelper_tp.helper_tp_ranks.size(); ++i) {
                if (i > 0u) rlist += "+";
                rlist += "gpu" + std::to_string(devs[static_cast<size_t>(out.ds4_rhelper_tp.helper_tp_ranks[i])].device_index);
            }
            std::snprintf(buf, sizeof buf, "helper_tp=%u(%s):%uL[%.1fGiB/%.1fGiB,%.0fGB/s]",
                          out.ds4_rhelper_tp.tp_degree, rlist.c_str(), layers,
                          static_cast<double>(lp.stage_bytes[s]) / (1024.0 * 1024.0 * 1024.0),
                          static_cast<double>(stage_budgets[s].usable_vram) / (1024.0 * 1024.0 * 1024.0),
                          stage_budgets[s].bw_gbps);
        } else {
            std::snprintf(buf, sizeof buf, "helper=gpu%d:%uL[%.1fGiB/%.1fGiB,%.0fGB/s]",
                          stage_budgets[s].device_index, layers,
                          static_cast<double>(lp.stage_bytes[s]) / (1024.0 * 1024.0 * 1024.0),
                          static_cast<double>(stage_budgets[s].usable_vram) / (1024.0 * 1024.0 * 1024.0),
                          stage_budgets[s].bw_gbps);
        }
        body += buf;
    }

    const std::string err = lp.tp.check();
    if (!err.empty()) throw std::runtime_error("multi-gpu: invalid lead-helper layer split: " + err);

    std::string prefix = out.lm_head_on_lead ? "lead-helper[head=lead" : "lead-helper[head=tail";
    if (rhelper_tp_active) {
        prefix += ",ds4_rhelper_tp=" + std::to_string(out.ds4_rhelper_tp.tp_degree) + "(" + out.ds4_rhelper_tp.reason + ")";
    } else if (is_ds4 && out.ds4_rhelper_tp.fallback) {
        prefix += ",ds4_rhelper_tp=" + out.ds4_rhelper_tp.reason;
    }
    prefix += "](";
    lp.summary     = prefix + body + ")";
    out.layer_plan = std::move(lp);
    out.summary    = out.layer_plan.summary;
    return out;
}

bool is_tp_in_scope_model(const std::string &module_id, const std::string &architecture) {
    // Empty module_id is allowed for generic/unit-test calls that do not specify a module.
    if (!module_id.empty()) {
        const bool in6 = (module_id == "qwen4moe" || module_id == "ik2" || module_id == "nemochonk" ||
                          module_id == "glm53" || module_id == "ds4" || module_id == "hy4");
        if (!in6) return false;
    }
    // Strictly exclude GLM-5.3-744B ("glm-dsa") and Inkling-2-Small variants from H21 TP.
    if (architecture == "glm-dsa" || architecture == "ik2_small" || architecture == "inkling2_small") {
        return false;
    }
    return true;
}

bool is_glm53_ep8_eligible(const TopologyInput &in, uint32_t tp_degree) {
    // P1-01/P1-02: real glm53_tp_can_shard in gpu_model.cpp has no whole-expert EP=8 executor
    // and strictly requires 256-block FFN width sharding (n_ff >= tp_degree * 256) and head pairs
    // (n_head >= 2 * tp_degree, even). Return false so standalone planning matches live execution.
    (void) in;
    (void) tp_degree;
    return false;
}

bool is_ik2_tp_eligible(const TopologyInput &in, uint32_t tp_degree) {
    // P1-01/P1-02: ik2 has no live intra-layer TP executor yet; refuse IK2 TP cleanly inside
    // standalone multi_gpu_plan.cpp as well as when a live model callback is present.
    (void) in;
    (void) tp_degree;
    return false;
}

namespace {

// Scale-invariant positive bandwidth weights: never clamps normalized fractions < 1.0 to 1.0.
std::vector<double> sanitized_bw_weights(const std::vector<DeviceBudget> &devs) {
    std::vector<double> w(devs.size(), 0.0);
    double min_pos = std::numeric_limits<double>::infinity();
    for (size_t i = 0u; i < devs.size(); ++i) {
        if (std::isfinite(devs[i].bw_gbps) && devs[i].bw_gbps > 0.0) {
            w[i]    = devs[i].bw_gbps;
            min_pos = std::min(min_pos, w[i]);
        }
    }
    if (!std::isfinite(min_pos)) {
        std::fill(w.begin(), w.end(), 1.0);
        return w;
    }
    for (double &v : w) {
        if (v <= 0.0) v = min_pos;
    }
    return w;
}

uint64_t checked_mul_u64(uint64_t a, uint64_t b) {
    if (a == 0ull || b == 0ull) return 0ull;
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

uint64_t checked_add_u64(uint64_t a, uint64_t b) {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

uint64_t ceil_div_u64(uint64_t num, uint64_t den) {
    if (den == 0ull || num == 0ull) return 0ull;
    return (num / den) + ((num % den) != 0ull ? 1ull : 0ull);
}

uint64_t estimate_tp_worker_bytes(const TopologyInput &in, uint32_t W, bool has_head_helper, bool head_tp_enabled) {
    if (W == 0u) return std::numeric_limits<uint64_t>::max();
    const uint64_t total_exp = checked_mul_u64(in.expert_bytes_per_layer, static_cast<uint64_t>(in.layer_in.n_layer));
    uint64_t exp_per_w       = ceil_div_u64(total_exp, W);
    // glm53 TP=3 with 256-aligned width (nb % 3 == 2, e.g. n_ff=2048 -> nb=8) uses an
    // unconditional 17/13/12 small-FFN-layer balance across ranks 0/1/2 in glm53_ff_range()
    // so Rank 0 offsets lm_head + MTP/DFlash2 residence while Rank 2 stays within budget.
    if (in.module_id == "glm53" && W == 3u && in.layer_in.n_layer >= 12u && in.n_ff >= 512u &&
        ((in.n_ff / 256u) % 3u) == 2u) {
        const uint64_t nb         = in.n_ff / 256u;
        const uint64_t slice_unit = in.expert_bytes_per_layer / nb;
        if (!has_head_helper && !head_tp_enabled) {
            const uint64_t r0_save = checked_mul_u64(3ull, slice_unit);
            exp_per_w              = (exp_per_w > r0_save) ? (exp_per_w - r0_save) : 0ull;
        } else if (has_head_helper && !head_tp_enabled) {
            exp_per_w = checked_add_u64(exp_per_w, checked_mul_u64(2ull, slice_unit));
        }
    }
    const uint64_t head_per_w =
        has_head_helper ? 0ull
                        : (head_tp_enabled ? ceil_div_u64(in.layer_in.head_bytes, W) : in.layer_in.head_bytes);
    if (in.module_id == "hy4") {
        // hy4 reports exact replicated non-sharded trunk bytes in dense_bytes_total (excluding embed/head).
        uint64_t need = checked_add_u64(exp_per_w, in.dense_bytes_total);
        need          = checked_add_u64(need, in.layer_in.embed_bytes);
        need          = checked_add_u64(need, head_per_w);
        return need;
    }
    // Non-hy4 models report dense_bytes_total = embed + head + non-routed dense trunk (from tp_geometry)
    // or caller-provided replicated trunk bytes when layer_in.embed_bytes/head_bytes are 0.
    // Replicated shared experts, norms, routers, HC/MLA projections stay resident on every TP worker.
    const uint64_t eh_sum = checked_add_u64(in.layer_in.embed_bytes, in.layer_in.head_bytes);
    uint64_t trunk_dense  = 0ull;
    if (in.dense_bytes_total >= eh_sum && eh_sum > 0ull) {
        trunk_dense = in.dense_bytes_total - eh_sum;
    } else if (in.dense_bytes_total > 0ull) {
        // Abstract capacity estimators (e.g. probe_plan with empty module_id and unset embed/head bytes)
        // pass total non-routed model bytes (including sharded attention/dense-FFN weights) in
        // dense_bytes_total; shard across W there while keeping full replication for real modules.
        trunk_dense = in.module_id.empty() ? ceil_div_u64(in.dense_bytes_total, W) : in.dense_bytes_total;
    } else if (total_exp == 0ull) {
        uint64_t sum_layers = 0ull;
        for (uint64_t lb : in.layer_in.layer_bytes) sum_layers = checked_add_u64(sum_layers, lb);
        trunk_dense = ceil_div_u64(sum_layers, W);
    }
    const uint64_t embed_per_w =
        (in.module_id == "glm53" || in.module_id == "nemochonk") ? 0ull : in.layer_in.embed_bytes;
    uint64_t need              = checked_add_u64(exp_per_w, head_per_w);
    need                       = checked_add_u64(need, embed_per_w);
    need                       = checked_add_u64(need, trunk_dense);
    return need;
}

uint64_t estimate_tp_helper_bytes(const TopologyInput &in) {
    return in.layer_in.head_bytes;
}

bool is_explicit_ds4_rhelper(const TopologyInput &in) {
    if (in.module_id != "ds4") return false;
    if (in.ds4_rhelper_tp_override > 0) return true;
    if (in.ds4_rhelper_tp_override < 0) {
        if (const char *rh = std::getenv("MAYA_DS4_RHELPER_TP"); rh && rh[0]) {
            bool inv = false;
            if (parse_ds4_rhelper_tp_env(rh, &inv) > 0 && !inv) return true;
        }
    }
    return false;
}

}  // namespace

std::vector<uint32_t> compute_bw_ratio_parts(const std::vector<DeviceBudget> &devs) {
    std::vector<uint32_t> parts(devs.size(), 1u);
    if (devs.size() < 2u) return parts;
    const std::vector<double> bws = sanitized_bw_weights(devs);
    double min_bw = bws[0];
    double max_bw = bws[0];
    for (size_t i = 1u; i < bws.size(); ++i) {
        min_bw = std::min(min_bw, bws[i]);
        max_bw = std::max(max_bw, bws[i]);
    }
    if (max_bw <= 1.25 * min_bw) {
        return parts;
    }
    uint32_t g = 0u;
    for (size_t i = 0u; i < bws.size(); ++i) {
        const long long r = std::llround(bws[i] / min_bw);
        parts[i] = static_cast<uint32_t>(std::max<long long>(1ll, r));
        g = (g == 0u) ? parts[i] : std::gcd(g, parts[i]);
    }
    if (g > 1u) {
        for (uint32_t &p : parts) p /= g;
    }
    return parts;
}

maya::multigpu::tp_plan plan_bw_weighted_tp(const std::vector<DeviceBudget> &devs, uint64_t total, uint64_t align) {
    if (devs.empty()) throw std::invalid_argument("plan_bw_weighted_tp: empty device list");
    if (align == 0u) throw std::invalid_argument("plan_bw_weighted_tp: align must be positive");
    // P1-05: reject unaligned tail totals instead of silently dropping alignment to 1.
    if (align > 1u && total > 0u && (total % align) != 0u) {
        throw std::invalid_argument("plan_bw_weighted_tp: total must be a multiple of align");
    }
    const uint32_t n_dev = static_cast<uint32_t>(devs.size());
    maya::multigpu::tp_plan p{};
    p.devices = n_dev;
    p.total   = total;
    p.shards.resize(n_dev);

    if (n_dev == 1u || total == 0u) {
        p.shards[0] = maya::multigpu::tp_shard{0u, 0u, total};
        for (uint32_t d = 1u; d < n_dev; ++d) {
            p.shards[d] = maya::multigpu::tp_shard{d, total, total};
        }
        return p;
    }

    const uint64_t eff_align = align;
    const uint64_t n_units   = total / eff_align;

    const std::vector<double> bws = sanitized_bw_weights(devs);
    double bw_sum = 0.0;
    for (double bw : bws) bw_sum += bw;

    // P1-04: scale-relative tolerance for binary64 representation rounding on exact rational ties
    // (e.g. 0.14/0.86 vs 140/860, or 0.58/0.42 vs 580/420 on 50,025 blocks).
    const double tie_eps =
        std::max(1e-12, static_cast<double>(n_units) * 64.0 * std::numeric_limits<double>::epsilon());
    std::vector<uint64_t> units(n_dev, 0ull);
    std::vector<double> rem(n_dev, 0.0);
    uint64_t assigned = 0ull;
    for (uint32_t d = 0u; d < n_dev; ++d) {
        const double ex = static_cast<double>(n_units) * bws[d] / bw_sum;
        uint64_t fl     = static_cast<uint64_t>(std::floor(ex + tie_eps));
        if (assigned + fl > n_units) fl = n_units - assigned;
        units[d] = fl;
        rem[d]   = std::max(0.0, ex - static_cast<double>(fl));
        assigned += fl;
    }
    while (assigned < n_units) {
        uint32_t best = 0u;
        for (uint32_t d = 1u; d < n_dev; ++d) {
            if (rem[d] > rem[best] + tie_eps ||
                (std::fabs(rem[d] - rem[best]) <= tie_eps && bws[d] > bws[best])) {
                best = d;
            }
        }
        ++units[best];
        rem[best] = -1.0;
        ++assigned;
    }
    // Guarantee every rank gets at least 1 aligned unit when n_units >= n_dev.
    if (n_units >= n_dev) {
        for (uint32_t d = 0u; d < n_dev; ++d) {
            if (units[d] == 0ull) {
                uint32_t donor = 0u;
                for (uint32_t k = 1u; k < n_dev; ++k) {
                    if (units[k] > units[donor]) donor = k;
                }
                if (units[donor] > 1ull) {
                    --units[donor];
                    ++units[d];
                }
            }
        }
    }

    uint64_t cur = 0ull;
    for (uint32_t d = 0u; d < n_dev; ++d) {
        const uint64_t hi = cur + units[d] * eff_align;
        p.shards[d] = maya::multigpu::tp_shard{d, cur, hi};
        cur = hi;
    }
    return p;
}

maya::multigpu::ep_plan plan_bw_weighted_ep(const std::vector<DeviceBudget> &devs, uint32_t n_expert,
                                            uint64_t per_exp_bytes, uint64_t lead_dense_bytes, int lead_rank) {
    if (devs.empty()) throw std::invalid_argument("plan_bw_weighted_ep: empty device list");
    const uint32_t n_dev = static_cast<uint32_t>(devs.size());
    const uint32_t lead  = (lead_rank >= 0 && static_cast<uint32_t>(lead_rank) < n_dev)
                               ? static_cast<uint32_t>(lead_rank)
                               : 0u;
    maya::multigpu::ep_plan ep{};
    ep.devices = n_dev;
    ep.experts = n_expert;
    ep.owner.assign(n_expert, lead);
    ep.load.assign(n_dev, 0ull);
    if (n_expert == 0u) return ep;

    const uint64_t eb = per_exp_bytes > 0ull ? per_exp_bytes : 1ull;
    if (n_dev == 1u) {
        if (per_exp_bytes > 0ull && has_known_vram(devs[0])) {
            const uint64_t room = (devs[0].usable_vram > lead_dense_bytes) ? (devs[0].usable_vram - lead_dense_bytes) : 0ull;
            if (room / per_exp_bytes < static_cast<uint64_t>(n_expert)) {
                throw std::runtime_error("plan_bw_weighted_ep: device VRAM capacity insufficient for routed experts");
            }
        }
        ep.load[0] = checked_mul_u64(static_cast<uint64_t>(n_expert), eb);
        return ep;
    }

    const std::vector<double> bws = sanitized_bw_weights(devs);
    double bw_sum = 0.0;
    for (double bw : bws) bw_sum += bw;

    const double tie_eps =
        std::max(1e-12, static_cast<double>(n_expert) * 64.0 * std::numeric_limits<double>::epsilon());
    std::vector<uint32_t> target(n_dev, 0u);
    std::vector<double> rem(n_dev, 0.0);
    uint32_t assigned = 0u;
    for (uint32_t d = 0u; d < n_dev; ++d) {
        const double ex = static_cast<double>(n_expert) * bws[d] / bw_sum;
        uint32_t fl     = static_cast<uint32_t>(std::floor(ex + tie_eps));
        if (assigned + fl > n_expert) fl = n_expert - assigned;
        target[d] = fl;
        rem[d]    = std::max(0.0, ex - static_cast<double>(fl));
        assigned += fl;
    }
    while (assigned < n_expert) {
        uint32_t best = 0u;
        for (uint32_t d = 1u; d < n_dev; ++d) {
            if (rem[d] > rem[best] + tie_eps ||
                (std::fabs(rem[d] - rem[best]) <= tie_eps && bws[d] > bws[best])) {
                best = d;
            }
        }
        ++target[best];
        rem[best] = -1.0;
        ++assigned;
    }
    if (n_expert >= n_dev) {
        for (uint32_t d = 0u; d < n_dev; ++d) {
            if (target[d] == 0u) {
                uint32_t donor = 0u;
                for (uint32_t k = 1u; k < n_dev; ++k) {
                    if (target[k] > target[donor]) donor = k;
                }
                if (target[donor] > 1u) {
                    --target[donor];
                    ++target[d];
                }
            }
        }
    }

    // P1-06: Cap per-device expert counts by known usable VRAM (separating unknown capacity
    // from exhausted 0 budget) and shift overflow strictly to peers with remaining headroom.
    // Never reassign excess experts back onto capped ranks.
    if (per_exp_bytes > 0ull) {
        std::vector<uint32_t> cap(n_dev, n_expert);
        for (uint32_t d = 0u; d < n_dev; ++d) {
            if (!has_known_vram(devs[d])) continue;
            const uint64_t fixed   = (d == lead) ? lead_dense_bytes : 0ull;
            const uint64_t room    = (devs[d].usable_vram > fixed) ? (devs[d].usable_vram - fixed) : 0ull;
            const uint64_t max_exp = room / per_exp_bytes;
            cap[d] = static_cast<uint32_t>(std::min<uint64_t>(max_exp, static_cast<uint64_t>(n_expert)));
        }
        uint32_t overflow = 0u;
        for (uint32_t d = 0u; d < n_dev; ++d) {
            if (target[d] > cap[d]) {
                overflow += (target[d] - cap[d]);
                target[d] = cap[d];
            }
        }
        std::vector<uint32_t> order(n_dev);
        for (uint32_t d = 0u; d < n_dev; ++d) order[d] = d;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            return bws[a] > bws[b];
        });
        for (uint32_t d : order) {
            if (overflow == 0u) break;
            if (target[d] < cap[d]) {
                const uint32_t take = std::min(overflow, cap[d] - target[d]);
                target[d] += take;
                overflow -= take;
            }
        }
        if (overflow > 0u) {
            throw std::runtime_error(
                "plan_bw_weighted_ep: aggregate device VRAM capacity insufficient for routed experts");
        }
    }

    // Assign hottest experts [0 .. target[lead]) to Lead, then remaining experts to helpers
    // in descending BW order so hot experts land on the fastest GPUs.
    uint32_t cur = 0u;
    for (uint32_t i = 0u; i < target[lead] && cur < n_expert; ++i, ++cur) {
        ep.owner[cur] = lead;
        ep.load[lead] = checked_add_u64(ep.load[lead], eb);
    }
    std::vector<uint32_t> helpers;
    for (uint32_t d = 0u; d < n_dev; ++d) {
        if (d != lead) helpers.push_back(d);
    }
    std::sort(helpers.begin(), helpers.end(), [&](uint32_t a, uint32_t b) {
        return bws[a] > bws[b];
    });
    for (uint32_t h : helpers) {
        for (uint32_t i = 0u; i < target[h] && cur < n_expert; ++i, ++cur) {
            ep.owner[cur] = h;
            ep.load[h]    = checked_add_u64(ep.load[h], eb);
        }
    }
    return ep;
}

HeadTpDecision evaluate_head_tp_policy(bool homogeneous_tp, uint32_t tp_degree, uint32_t n_vocab,
                                       bool allow_head_tp, bool dfly2_active, bool dfly2_own_lm_head) {
    HeadTpDecision d{};
    if (tp_degree <= 1u) {
        d.status = "off(single)";
        return d;
    }
    if (!allow_head_tp) {
        d.status = "off(disabled)";
        return d;
    }
    if (!homogeneous_tp) {
        d.status = "off(heterogeneous)";
        return d;
    }
    // Mandatory DFly2.1 guard (012242b5): shared-head DFly2.1 drafter packs require
    // replicated LM head weights so df.snap and drafter verification agree on head_tp=false.
    if (dfly2_active && !dfly2_own_lm_head) {
        d.enabled          = false;
        d.guarded_by_dfly2 = true;
        d.status           = "off(dfly2.1-guard)";
        return d;
    }
    if (n_vocab < tp_degree) {
        d.status = "off(small-vocab)";
        return d;
    }
    d.enabled    = true;
    d.vocab_plan = maya::multigpu::plan_uneven_tp(tp_degree, n_vocab);
    char buf[96];
    std::snprintf(buf, sizeof buf, "on(tp=%u,vocab=%u)", tp_degree, n_vocab);
    d.status = buf;
    return d;
}

std::string format_tp_split_summary(const MultiGpuPlan &plan, const std::vector<int> &device_ids,
                                    const std::string &allreduce_transport) {
    std::string devs_str = "[";
    for (size_t i = 0; i < device_ids.size(); ++i) {
        if (i > 0u) devs_str += ",";
        devs_str += std::to_string(device_ids[i]);
    }
    devs_str += "]";

    const std::string ar = allreduce_transport.empty() ? "none" : allreduce_transport;
    if (plan.topology == MultiGpuTopology::TensorParallel) {
        const uint32_t tp_deg = static_cast<uint32_t>(
            !plan.tp_worker_ranks.empty()
                ? plan.tp_worker_ranks.size()
                : (!device_ids.empty() ? device_ids.size() : plan.layer_plan.tp.devices));
        std::string out = "TP=" + std::to_string(tp_deg);
        if (plan.use_expert_parallel && plan.ep_degree >= 2u) {
            out += "/EP=" + std::to_string(plan.ep_degree);
        }
        if (plan.tp_head_helper_rank >= 0) {
            const int head_dev =
                (static_cast<size_t>(plan.tp_head_helper_rank) < device_ids.size())
                    ? device_ids[static_cast<size_t>(plan.tp_head_helper_rank)]
                    : plan.tp_head_helper_rank;
            out += "+helper(head=gpu" + std::to_string(head_dev) + ")";
        }
        out += " devs=" + devs_str +
               " allreduce=" + ar +
               " shared_experts=" + (plan.replicate_shared_experts ? "replicated" : "sharded") +
               " head_tp=" + plan.head_tp_status;
        if (!plan.layer_plan.summary.empty()) {
            out += " split=[" + plan.layer_plan.summary + "]";
        }
        return out;
    }
    if (plan.topology == MultiGpuTopology::LeadHelper) {
        std::string out = plan.summary + " devs=" + devs_str + " allreduce=" + ar +
                          " head_tp=" + plan.head_tp_status;
        if (plan.tp_vetoed && !plan.tp_veto_reason.empty()) {
            out += " tp_veto=" + plan.tp_veto_reason;
        }
        if (!plan.layer_plan.summary.empty()) {
            out += " split=[" + plan.layer_plan.summary + "]";
        }
        return out;
    }
    std::string out = plan.summary + " devs=" + devs_str + " head_tp=" + plan.head_tp_status;
    if (plan.tp_vetoed && !plan.tp_veto_reason.empty()) {
        out += " tp_veto=" + plan.tp_veto_reason;
    }
    return out;
}

std::vector<TpStageGroup> plan_ds4_tp_stage_groups(const std::vector<DeviceBudget> &devs, const TopologyInput &in) {
    std::vector<TpStageGroup> groups;
    if (in.module_id != "ds4" || devs.size() < 2u || in.layer_in.n_layer == 0u || !in.layer_in.manual_counts.empty()) {
        return groups;
    }
    if (const char *env = std::getenv("MAYA_DS4_TP_GROUPS"); env && env[0]) {
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 || std::strcmp(env, "false") == 0) {
            return groups;
        }
    }
    // Respect explicit single-group MAYA_DS4_RHELPER_TP override when specified (auto or explicit 2..8).
    if (is_explicit_ds4_rhelper(in)) return groups;

    const uint32_t n_dev   = static_cast<uint32_t>(devs.size());
    const uint32_t n_layer = in.layer_in.n_layer;
    const uint32_t n_head  = in.n_head;
    if (n_head < 2u) return groups;

    double min_bw = devs[0].bw_gbps, max_bw = devs[0].bw_gbps;
    double min_spd = devs[0].speed_score, max_spd = devs[0].speed_score;
    uint64_t min_vram = std::numeric_limits<uint64_t>::max(), max_vram = 0ull;
    bool all_vram_known = true, any_vram_known = false;
    bool any_integrated = false, any_discrete = false;
    bool arch_differs = false;
    const int lead_rank = select_lead_rank(devs);

    for (uint32_t d = 0; d < n_dev; ++d) {
        min_bw   = std::min(min_bw, std::max(1.0, devs[d].bw_gbps));
        max_bw   = std::max(max_bw, std::max(1.0, devs[d].bw_gbps));
        min_spd  = std::min(min_spd, std::max(1e-6, devs[d].speed_score));
        max_spd  = std::max(max_spd, std::max(1e-6, devs[d].speed_score));
        const bool vk = has_known_vram(devs[d]);
        all_vram_known = all_vram_known && vk;
        any_vram_known = any_vram_known || vk;
        if (vk) {
            min_vram = std::min(min_vram, devs[d].usable_vram);
            max_vram = std::max(max_vram, devs[d].usable_vram);
        }
        any_integrated = any_integrated || devs[d].integrated;
        any_discrete   = any_discrete || !devs[d].integrated;
        if (!devs[0].arch.empty() && !devs[d].arch.empty() && devs[0].arch != devs[d].arch) arch_differs = true;
    }
    if (!any_vram_known) min_vram = 0ull;

    const bool is_homog =
        (!any_integrated || !any_discrete) && !arch_differs &&
        (max_spd <= 1.25 * min_spd) && (max_bw <= 1.25 * min_bw) &&
        (!any_vram_known || (all_vram_known && (max_vram == 0ull || min_vram * 100ull >= max_vram * 70ull)));

    std::vector<bool> group_vram_known;
    auto push_group = [&](const std::vector<int> &ranks, bool is_lead) {
        TpStageGroup g{};
        g.ranks   = ranks;
        g.is_lead = is_lead;
        uint64_t mv = std::numeric_limits<uint64_t>::max();
        bool any_k  = false;
        double bw_s = 0.0;
        for (int r : ranks) {
            const auto &db = devs[static_cast<size_t>(r)];
            if (has_known_vram(db)) {
                any_k = true;
                if (db.usable_vram < mv) mv = db.usable_vram;
            }
            bw_s += std::max(1.0, db.bw_gbps);
        }
        g.vram_bytes = any_k ? checked_mul_u64(mv, static_cast<uint64_t>(ranks.size())) : 0ull;
        g.bw_gbps    = bw_s;
        groups.push_back(std::move(g));
        group_vram_known.push_back(any_k);
    };

    auto ds4_tp_ok = [&](uint32_t deg) -> bool {
        return !in.tp_can_shard || in.tp_can_shard(deg);
    };

    if (is_homog) {
        // Homogeneous devices:
        //   - For 8 GPUs: use 2x TP4 when model exceeds 4-GPU VRAM (e.g. 240 GiB DS4) or n_head % 8 != 0;
        //     otherwise keep 1x TP8 so homogeneous TP=8 contracts stay intact.
        //   - For 4 GPUs: 1x TP4. For 2 GPUs: 1x TP2. For 6 GPUs: 3x TP2.
        //   - For 12 or 16 GPUs: prefer TP4 x (n_dev / 4) when model exceeds 4-GPU VRAM (or VRAM unknown),
        //     else fall through to TP2 x (n_dev / 2).
        //   - For any even n_dev <= 16 (including 10 -> 5x TP2, 14 -> 7x TP2): TP2 x (n_dev / 2).
        uint64_t total_model_bytes = in.layer_in.embed_bytes + in.layer_in.head_bytes;
        for (uint64_t lb : in.layer_in.layer_bytes) total_model_bytes += lb;
        uint32_t tp_deg = 0u;
        uint32_t n_grp  = 0u;
        if (n_dev == 8u && (n_head % 4u) == 0u && n_layer >= 2u && ds4_tp_ok(4u) &&
            ((n_head % 8u) != 0u || !ds4_tp_ok(8u) ||
             (all_vram_known && total_model_bytes > checked_mul_u64(4ull, min_vram)))) {
            tp_deg = 4u;
            n_grp  = 2u;
        } else if (n_dev == 8u && (n_head % 8u) == 0u && ds4_tp_ok(8u)) {
            tp_deg = 8u;
            n_grp  = 1u;
        } else if (n_dev == 4u && (n_head % 4u) == 0u && ds4_tp_ok(4u)) {
            tp_deg = 4u;
            n_grp  = 1u;
        } else if ((n_dev == 12u || n_dev == 16u) && (n_head % 4u) == 0u && n_layer >= (n_dev / 4u) &&
                   ds4_tp_ok(4u) &&
                   (!all_vram_known || total_model_bytes > checked_mul_u64(4ull, min_vram))) {
            tp_deg = 4u;
            n_grp  = n_dev / 4u;
        } else if ((n_dev % 2u) == 0u && n_dev <= 16u && (n_head % 2u) == 0u && n_layer >= (n_dev / 2u) &&
                   ds4_tp_ok(2u)) {
            tp_deg = 2u;
            n_grp  = n_dev / 2u;
        } else {
            return groups;
        }
        for (uint32_t g = 0; g < n_grp; ++g) {
            std::vector<int> rk;
            rk.reserve(tp_deg);
            for (uint32_t i = 0; i < tp_deg; ++i) rk.push_back(static_cast<int>(g * tp_deg + i));
            push_group(rk, g == 0u);
        }
    } else {
        // Heterogeneous rig (e.g. 9 GPUs: Lead GPU 0 + 8x homogeneous helpers -> Lead + 2x TP4).
        std::vector<int> helpers;
        for (uint32_t d = 0; d < n_dev; ++d) {
            if (static_cast<int>(d) != lead_rank) helpers.push_back(static_cast<int>(d));
        }
        std::vector<int> best_homog;
        double best_bw = -1.0;
        for (size_t i = 0; i < helpers.size(); ++i) {
            std::vector<int> sub;
            double bws = 0.0;
            const DeviceBudget &anchor = devs[static_cast<size_t>(helpers[i])];
            for (int h : helpers) {
                if (helpers_homogeneous(anchor, devs[static_cast<size_t>(h)])) {
                    sub.push_back(h);
                    bws += std::max(1.0, devs[static_cast<size_t>(h)].bw_gbps);
                }
            }
            if (sub.size() > best_homog.size() || (sub.size() == best_homog.size() && bws > best_bw)) {
                best_homog = std::move(sub);
                best_bw    = bws;
            }
        }
        const size_t nh = best_homog.size();
        if (nh >= 8u && (n_head % 4u) == 0u && n_layer >= 3u && ds4_tp_ok(4u)) {
            push_group({lead_rank}, true);
            push_group(std::vector<int>(best_homog.begin(), best_homog.begin() + 4), false);
            push_group(std::vector<int>(best_homog.begin() + 4, best_homog.begin() + 8), false);
        } else if (nh >= 4u && (n_head % 4u) == 0u && n_layer >= 2u && ds4_tp_ok(4u)) {
            push_group({lead_rank}, true);
            push_group(std::vector<int>(best_homog.begin(), best_homog.begin() + 4), false);
        } else if (nh >= 2u && (n_head % 2u) == 0u && n_layer >= 2u && ds4_tp_ok(2u)) {
            push_group({lead_rank}, true);
            push_group(std::vector<int>(best_homog.begin(), best_homog.begin() + 2), false);
        } else {
            return groups;
        }
    }

    // P1-06: distinguish known exhausted-0 group budget from unknown VRAM; decline DS4 TP groups
    // whenever a required stage group has known 0 usable VRAM rather than treating 0 as unbounded.
    const uint32_t S = static_cast<uint32_t>(groups.size());
    for (uint32_t s = 0; s < S; ++s) {
        if (group_vram_known[s] && groups[s].vram_bytes == 0ull) {
            groups.clear();
            return groups;
        }
    }

    const uint64_t l0_bytes = in.layer_in.layer_bytes.empty() ? 0ull : in.layer_in.layer_bytes[0];
    const uint64_t head_fixed_bytes = checked_add_u64(in.layer_in.head_bytes, in.head_extra_bytes);
    const bool lead_fits_head =
        (!is_homog && S > 1u && in.allow_lm_head_on_lead) &&
        (!group_vram_known[0] ||
         checked_add_u64(checked_add_u64(in.layer_in.embed_bytes, head_fixed_bytes), l0_bytes) <=
             groups[0].vram_bytes);
    for (uint32_t s = 0; s < S; ++s) {
        groups[s].stage_idx  = s;
        groups[s].holds_head = lead_fits_head ? (s == 0u) : (s + 1u == S);
    }

    // Weight layer counts across stage groups by net usable VRAM so expert VRAM residency is balanced.
    std::vector<double> weights(S, 1.0);
    double w_sum = 0.0;
    for (uint32_t s = 0; s < S; ++s) {
        uint64_t fixed = 0ull;
        if (s == 0u) fixed = checked_add_u64(fixed, in.layer_in.embed_bytes);
        if (groups[s].holds_head) fixed = checked_add_u64(fixed, head_fixed_bytes);
        const uint64_t net_v =
            !group_vram_known[s]
                ? (16ull << 30)
                : ((groups[s].vram_bytes > fixed) ? (groups[s].vram_bytes - fixed) : (64ull << 20));
        // A single-GPU Lead stage runs at TP=1 (holding full-width activations + head) while TP=4
        // helper groups run at ~2x aggregate VRAM bandwidth, so give TP=1 Lead a modest 0.72x layer
        // share to raise its hot-expert VRAM hit rate and minimize per-layer latency.
        const double tp_balance = (S > 1u && groups[s].ranks.size() == 1u) ? 0.72 : 1.0;
        weights[s] = static_cast<double>(net_v) * tp_balance;
        w_sum += weights[s];
    }

    std::vector<uint32_t> counts(S, 0u);
    std::vector<double> rem(S, 0.0);
    uint32_t assigned = 0u;
    for (uint32_t s = 0; s < S; ++s) {
        const double ex = static_cast<double>(n_layer) * weights[s] / std::max(1.0, w_sum);
        counts[s]       = static_cast<uint32_t>(std::floor(ex));
        rem[s]          = ex - static_cast<double>(counts[s]);
        assigned += counts[s];
    }
    while (assigned < n_layer) {
        uint32_t best = 0u;
        for (uint32_t s = 1u; s < S; ++s) {
            if (rem[s] > rem[best]) best = s;
        }
        ++counts[best];
        rem[best] = -1.0;
        ++assigned;
    }
    // Guarantee at least 1 layer per stage group when n_layer >= S.
    if (n_layer >= S) {
        for (uint32_t s = 0; s < S; ++s) {
            if (counts[s] == 0u) {
                uint32_t donor = 0u;
                for (uint32_t k = 1u; k < S; ++k) {
                    if (counts[k] > counts[donor]) donor = k;
                }
                if (counts[donor] > 1u) {
                    --counts[donor];
                    ++counts[s];
                }
            }
        }
    }

    uint32_t cur = 0u;
    for (uint32_t s = 0; s < S; ++s) {
        groups[s].layer_begin = cur;
        groups[s].layer_end   = cur + counts[s];
        cur += counts[s];
        uint64_t sb = 0ull;
        if (s == 0u) sb = checked_add_u64(sb, in.layer_in.embed_bytes);
        if (groups[s].holds_head) sb = checked_add_u64(sb, head_fixed_bytes);
        for (uint32_t il = groups[s].layer_begin; il < groups[s].layer_end && il < in.layer_in.layer_bytes.size(); ++il) {
            sb += in.layer_in.layer_bytes[il];
        }
        groups[s].stage_bytes = sb;
    }
    return groups;
}

MultiGpuPlan plan_multi_gpu_topology(const std::vector<DeviceBudget> &devs, const TopologyInput &in) {
    if (devs.empty()) throw std::invalid_argument("multi-gpu: no devices provided");
    validate_repeated_core_max_layers(in.layer_in);

    // P1-02: classify whether standalone planning received complete execution geometry
    // (module_id, architecture, shared/routed FF width, active worker set, and live tp_can_shard).
    auto finalize_plan_meta = [&](MultiGpuPlan p) -> MultiGpuPlan {
        std::vector<std::string> missing;
        if (in.module_id.empty()) missing.push_back("module_id");
        if (in.architecture.empty()) missing.push_back("architecture");
        if (in.n_ff == 0u) missing.push_back("ff_width");
        if (devs.size() >= 2u && in.active_worker_ranks.empty()) missing.push_back("active_worker_set");
        if (devs.size() >= 2u && !in.tp_can_shard) missing.push_back("tp_can_shard_predicate");
        if (!missing.empty()) {
            p.is_incomplete_geometry_estimate = true;
            p.execution_verified              = false;
            std::string reason                = "estimate_pending_execution_checks(missing:";
            for (size_t i = 0; i < missing.size(); ++i) {
                if (i > 0u) reason += ",";
                reason += missing[i];
            }
            reason += ")";
            p.incomplete_geometry_reason = std::move(reason);
        } else {
            p.is_incomplete_geometry_estimate = false;
            p.execution_verified              = true;
            p.incomplete_geometry_reason.clear();
        }
        return p;
    };

    MultiGpuPlan out{};
    const uint32_t n_dev = static_cast<uint32_t>(devs.size());
    if (n_dev == 1u) {
        out.topology       = MultiGpuTopology::Single;
        out.layer_plan     = plan_layer_split(devs, in.layer_in);
        out.lead_rank      = 0;
        out.is_homogeneous = true;
        out.head_tp_status = "off(single)";
        out.summary        = "single(" + out.layer_plan.summary + ")";
        return finalize_plan_meta(std::move(out));
    }

    std::string mode = in.preferred_mode;
    if (mode.empty()) {
        if (const char *env = std::getenv("MAYA_MULTI_GPU_MODE"); env && env[0]) {
            mode = env;
        } else {
            mode = "auto";
        }
    }

    const bool tp_in_scope = is_tp_in_scope_model(in.module_id, in.architecture);

    if (mode == "tp" && !tp_in_scope) {
        throw std::invalid_argument(
            "multi-gpu: TP is restricted to in-scope models (qwen4moe, ik2, nemochonk, glm53, ds4, hy4)");
    }

    // Explicit --layer-split counts, pipeline mode, or out-of-scope models always select Pipeline.
    if (!in.layer_in.manual_counts.empty() || mode == "pipeline" || (!tp_in_scope && mode != "lead-helper")) {
        out.topology       = MultiGpuTopology::Pipeline;
        out.layer_plan     = plan_layer_split(devs, in.layer_in);
        out.head_tp_status = tp_in_scope ? "off(pipeline)" : "off(out-of-scope)";
        out.summary        = "pipeline(" + out.layer_plan.summary + ")";
        return finalize_plan_meta(std::move(out));
    }

    double min_bw = devs[0].bw_gbps, max_bw = devs[0].bw_gbps;
    double min_spd = devs[0].speed_score, max_spd = devs[0].speed_score;
    uint64_t min_vram = devs[0].usable_vram, max_vram = devs[0].usable_vram;
    bool all_vram_known = true;
    bool any_vram_known = false;
    bool any_integrated = false, any_discrete = false;
    for (uint32_t d = 0; d < n_dev; ++d) {
        min_bw   = std::min(min_bw, std::max(1.0, devs[d].bw_gbps));
        max_bw   = std::max(max_bw, std::max(1.0, devs[d].bw_gbps));
        min_spd  = std::min(min_spd, std::max(1e-6, devs[d].speed_score));
        max_spd  = std::max(max_spd, std::max(1e-6, devs[d].speed_score));
        const bool vk = has_known_vram(devs[d]);
        all_vram_known = all_vram_known && vk;
        any_vram_known = any_vram_known || vk;
        if (vk) {
            min_vram = (d == 0 || !has_known_vram(devs[0])) ? devs[d].usable_vram : std::min(min_vram, devs[d].usable_vram);
            max_vram = (d == 0 || !has_known_vram(devs[0])) ? devs[d].usable_vram : std::max(max_vram, devs[d].usable_vram);
        }
        any_integrated = any_integrated || devs[d].integrated;
        any_discrete   = any_discrete || !devs[d].integrated;
    }
    if (any_vram_known) {
        min_vram = std::numeric_limits<uint64_t>::max();
        max_vram = 0ull;
        for (uint32_t d = 0; d < n_dev; ++d) {
            if (!has_known_vram(devs[d])) continue;
            min_vram = std::min(min_vram, devs[d].usable_vram);
            max_vram = std::max(max_vram, devs[d].usable_vram);
        }
    }

    const bool is_homogeneous =
        (!any_integrated || !any_discrete) && (max_spd <= 1.25 * min_spd) && (max_bw <= 1.25 * min_bw) &&
        (!any_vram_known || (all_vram_known && (max_vram == 0ull || min_vram * 100ull >= max_vram * 70ull)));

    const uint64_t total_exp_bytes = checked_mul_u64(in.expert_bytes_per_layer, static_cast<uint64_t>(in.layer_in.n_layer));
    const uint64_t per_exp_bytes   = (in.n_expert > 0u) ? (total_exp_bytes / in.n_expert) : 0ull;

    const bool weighted_tp_allowed = supports_weighted_asymmetric_tp(in.module_id);
    const bool is_plugin_module    = !weighted_tp_allowed;
    const int selected_lead_rank   = select_lead_rank(devs);

    // P1-06: unified final per-owner VRAM fit check after ALL fixed (embed, head, replicated trunk)
    // and sharded (routed experts, optional head_tp) charges across EVERY owning device (zero unbacked
    // slack allowance).
    auto tp_owners_fit = [&](const std::vector<int> &workers, int head_helper, bool worker_executes_head_tp) -> bool {
        if (workers.empty()) return false;
        const uint32_t W = static_cast<uint32_t>(workers.size());
        if (head_helper >= 0) {
            const DeviceBudget &hdev   = devs[static_cast<size_t>(head_helper)];
            const uint64_t helper_need = estimate_tp_helper_bytes(in);
            if (has_known_vram(hdev) && helper_need > hdev.usable_vram) return false;
            const uint64_t worker_need =
                estimate_tp_worker_bytes(in, W, /*has_head_helper=*/true, /*head_tp=*/false);
            for (int wr : workers) {
                const DeviceBudget &wd = devs[static_cast<size_t>(wr)];
                if (has_known_vram(wd) && worker_need > wd.usable_vram) return false;
            }
            return true;
        }
        const uint64_t worker0_need =
            estimate_tp_worker_bytes(in, W, /*has_head_helper=*/false, worker_executes_head_tp);
        const uint64_t peer_need =
            estimate_tp_worker_bytes(in, W, /*has_head_helper=*/!worker_executes_head_tp, worker_executes_head_tp);
        for (size_t i = 0; i < workers.size(); ++i) {
            const DeviceBudget &wd = devs[static_cast<size_t>(workers[i])];
            const uint64_t need_i  = (i == 0u) ? worker0_need : peer_need;
            if (has_known_vram(wd) && need_i > wd.usable_vram) return false;
        }
        return true;
    };

    // Pre-allocation TP eligibility gate (R1) + standalone real executable geometry limits (P1-01/P1-02).
    bool tp_vetoed_any = false;
    std::string tp_veto_reason_str;
    auto check_standalone_tp_limits = [&](uint32_t deg) -> bool {
        if (deg < 2u || deg > 8u) {
            tp_vetoed_any      = true;
            tp_veto_reason_str = "ineligible(tp=" + std::to_string(deg) + ")";
            return false;
        }
        if (in.module_id == "ik2" && !is_ik2_tp_eligible(in, deg)) {
            tp_vetoed_any      = true;
            tp_veto_reason_str = "ineligible(ik2_tp=" + std::to_string(deg) + ")";
            return false;
        }
        if (in.module_id == "glm53") {
            // Real glm53_tp_can_shard requires even n_head >= 2*deg (head-pair eligibility)
            // and 256-aligned routed width n_ff >= deg*256 (no EP8 whole-expert executor).
            if (in.n_head < 2u * deg || (in.n_head % 2u) != 0u) {
                tp_vetoed_any      = true;
                tp_veto_reason_str = "ineligible(glm53_heads,tp=" + std::to_string(deg) + ")";
                return false;
            }
            if (in.n_ff < deg * 256u || (in.n_ff % 256u) != 0u) {
                tp_vetoed_any      = true;
                tp_veto_reason_str = "ineligible(glm53_ff=" + std::to_string(in.n_ff) + ",tp=" +
                                     std::to_string(deg) + ")";
                return false;
            }
        }
        if (in.n_head == 0u && in.n_expert == 0u) {
            tp_vetoed_any      = true;
            tp_veto_reason_str = "ineligible(tp=" + std::to_string(deg) + ")";
            return false;
        }
        if (in.n_head > 0u && in.n_head < deg) {
            tp_vetoed_any      = true;
            tp_veto_reason_str = "ineligible(tp=" + std::to_string(deg) + ")";
            return false;
        }
        return true;
    };
    auto check_tp_eligible = [&](uint32_t deg) -> bool {
        if (!check_standalone_tp_limits(deg)) return false;
        if (!in.tp_can_shard) return true;
        if (in.tp_can_shard(deg)) return true;
        tp_vetoed_any      = true;
        tp_veto_reason_str = "ineligible(tp=" + std::to_string(deg) + ")";
        return false;
    };

    auto build_tp = [&]() -> MultiGpuPlan {
        MultiGpuPlan p{};
        p.topology                 = MultiGpuTopology::TensorParallel;
        p.is_homogeneous           = is_homogeneous;
        p.replicate_shared_experts = true;  // shared experts, norms, and routers stay replicated across TP ranks
        p.tp_worker_ranks.reserve(n_dev);
        for (uint32_t d = 0; d < n_dev; ++d) p.tp_worker_ranks.push_back(static_cast<int>(d));
        p.tp_head_helper_rank = -1;
        const bool glm53_ep8  = is_glm53_ep8_eligible(in, n_dev);
        if (glm53_ep8) {
            p.use_expert_parallel = true;
            p.ep_degree           = n_dev;
        }
        p.bw_ratio_parts = compute_bw_ratio_parts(devs);
        const std::vector<double> sbw = sanitized_bw_weights(devs);
        double bw_sum = 0.0;
        for (double bw : sbw) bw_sum += bw;
        p.bw_weights.resize(n_dev);
        for (uint32_t d = 0; d < n_dev; ++d) p.bw_weights[d] = sbw[d] / bw_sum;
        if (in.n_head > 0u) p.head_tp = maya::multigpu::plan_uneven_tp(n_dev, in.n_head);
        if (in.n_kv_head > 0u) p.kv_tp = maya::multigpu::plan_uneven_tp(n_dev, in.n_kv_head);
        if (in.n_expert > 0u) {
            std::vector<uint64_t> eb(in.n_expert, per_exp_bytes > 0u ? per_exp_bytes : 1ull);
            p.expert_ep = maya::multigpu::plan_expert_parallel(n_dev, eb.data(), in.n_expert, nullptr);
        }
        const HeadTpDecision hdec = evaluate_head_tp_policy(
            is_homogeneous, n_dev, in.n_vocab, in.allow_head_tp, in.dfly2_active, in.dfly2_own_lm_head);
        p.head_tp_enabled          = hdec.enabled;
        p.head_tp_guarded_by_dfly2 = hdec.guarded_by_dfly2;
        p.head_tp_status           = hdec.status;
        p.vocab_head_tp            = hdec.vocab_plan;
        p.layer_plan               = plan_layer_split(devs, in.layer_in);
        char buf[352];
        if (glm53_ep8) {
            std::snprintf(buf, sizeof buf,
                          "TP=%u/EP=%u(n_ff=%u,heads=%u,kv=%u,experts=%u,homog=%d,shared_experts=replicated,head_tp=%s)",
                          n_dev, n_dev, in.n_ff, in.n_head, in.n_kv_head, in.n_expert, is_homogeneous ? 1 : 0,
                          p.head_tp_status.c_str());
        } else {
            std::snprintf(buf, sizeof buf, "TP=%u(heads=%u,kv=%u,experts=%u,homog=%d,shared_experts=replicated,head_tp=%s)",
                          n_dev, in.n_head, in.n_kv_head, in.n_expert, is_homogeneous ? 1 : 0, p.head_tp_status.c_str());
        }
        p.summary = buf;
        return p;
    };

    // Generalized homogeneous TP worker subgroup + dedicated fast Lead head-helper
    // (e.g. 1x fast 24 GiB Lead + 2/4/8x homogeneous 16 GiB workers) across all 6 in-scope models
    // (qwen4moe, ik2, nemochonk, glm53, ds4, hy4).
    auto try_build_tp_with_helper = [&]() -> bool {
        if (is_homogeneous || !tp_in_scope || n_dev < 3u || in.n_head < 2u) return false;
        // Group candidate homogeneous worker subsets by matching BW, speed, and VRAM (within 1.25x / 70%).
        std::vector<int> best_workers;
        for (uint32_t seed = 0; seed < n_dev; ++seed) {
            if (devs[seed].integrated) continue;
            std::vector<int> grp;
            for (uint32_t d = 0; d < n_dev; ++d) {
                if (devs[d].integrated) continue;
                const double bw_a  = std::max(1.0, devs[seed].bw_gbps);
                const double bw_b  = std::max(1.0, devs[d].bw_gbps);
                const double spd_a = std::max(1e-6, devs[seed].speed_score);
                const double spd_b = std::max(1e-6, devs[d].speed_score);
                const uint64_t va  = devs[seed].usable_vram;
                const uint64_t vb  = devs[d].usable_vram;
                const bool k_a     = has_known_vram(devs[seed]);
                const bool k_b     = has_known_vram(devs[d]);
                const bool bw_ok   = (std::max(bw_a, bw_b) <= 1.25 * std::min(bw_a, bw_b));
                const bool spd_ok  = (std::max(spd_a, spd_b) <= 1.25 * std::min(spd_a, spd_b));
                const bool vr_ok   = (!k_a && !k_b) ||
                                     (k_a && k_b && (std::max(va, vb) == 0ull ||
                                                     std::min(va, vb) * 100ull >= std::max(va, vb) * 70ull));
                if (bw_ok && spd_ok && vr_ok) {
                    grp.push_back(static_cast<int>(d));
                }
            }
            if (grp.size() == n_dev) continue;
            // Pick largest supported eligible TP degree W in {8, 4, 2} for this model.
            uint32_t W = 0u;
            for (uint32_t cand : {8u, 4u, 2u}) {
                if (grp.size() < cand || in.n_head < cand) continue;
                const bool geom_ok = (in.module_id == "glm53")
                                         ? (in.n_head >= 2u * cand && (in.n_head % 2u) == 0u &&
                                            in.n_ff >= cand * 256u && (in.n_ff % 256u) == 0u)
                                         : (((in.n_head % cand) == 0u) ||
                                            (in.module_id == "nemochonk" && in.n_head >= cand));
                if (!geom_ok) continue;
                if (!check_tp_eligible(cand)) continue;
                W = cand;
                break;
            }
            if (W < 2u) continue;
            grp.resize(W);
            if (grp.size() > best_workers.size()) {
                best_workers = std::move(grp);
            }
        }
        if (best_workers.size() < 2u) return false;

        // P1-03: only HY4 executes a separate Lead head-helper stage; non-HY4 routes execute
        // the LM head on worker 0 (best_workers[0]), so charge full head_bytes to worker 0
        // and never claim an uninstantiated separate head helper.
        const bool separate_head_helper = (in.module_id == "hy4");
        int helper = -1;
        if (separate_head_helper) {
            for (uint32_t d = 0; d < n_dev; ++d) {
                if (std::find(best_workers.begin(), best_workers.end(), static_cast<int>(d)) != best_workers.end()) {
                    continue;
                }
                if (helper < 0 || devs[d].speed_score > devs[static_cast<size_t>(helper)].speed_score) {
                    helper = static_cast<int>(d);
                }
            }
            if (helper < 0) return false;
        }

        const uint32_t W = static_cast<uint32_t>(best_workers.size());
        // P1-06: enforce exact per-owner fit check after all fixed + sharded charges (zero unbacked slack).
        if (!tp_owners_fit(best_workers, separate_head_helper ? helper : -1, /*worker_executes_head_tp=*/false)) {
            return false;
        }

        out.topology                 = MultiGpuTopology::TensorParallel;
        out.is_homogeneous           = false;
        out.replicate_shared_experts = true;
        out.tp_worker_ranks          = best_workers;
        out.tp_head_helper_rank      = separate_head_helper ? helper : -1;
        out.lead_rank                = separate_head_helper ? helper : best_workers[0];
        out.helper_ranks             = best_workers;
        out.head_tp_enabled          = false;
        out.head_tp_guarded_by_dfly2 = in.dfly2_active && !in.dfly2_own_lm_head;
        out.head_tp_status           = out.head_tp_guarded_by_dfly2
                                           ? "off(dfly2.1-guard)"
                                           : (separate_head_helper ? "off(helper)" : "off(heterogeneous)");
        out.bw_ratio_parts = compute_bw_ratio_parts(devs);
        const std::vector<double> sbw = sanitized_bw_weights(devs);
        double bw_sum = 0.0;
        for (double bw : sbw) bw_sum += bw;
        out.bw_weights.resize(n_dev);
        for (uint32_t d = 0; d < n_dev; ++d) out.bw_weights[d] = sbw[d] / bw_sum;
        if (in.n_head > 0u) out.head_tp = maya::multigpu::plan_uneven_tp(W, in.n_head);
        if (in.n_kv_head > 0u) out.kv_tp = maya::multigpu::plan_uneven_tp(W, in.n_kv_head);
        if (in.n_expert > 0u) {
            std::vector<uint64_t> eb(in.n_expert, per_exp_bytes > 0u ? per_exp_bytes : 1ull);
            out.expert_ep = maya::multigpu::plan_expert_parallel(W, eb.data(), in.n_expert, nullptr);
        }
        // Plan layer split strictly across the W TP workers (excluding non-worker GPUs) so shard count <= 8,
        // and carry the explicit shard-to-device map (P1-14). Zero head_bytes only when a separate HY4 head
        // helper holds the head; non-HY4 routes keep head_bytes on the worker plan (P1-03/P1-06).
        std::vector<DeviceBudget> worker_devs;
        worker_devs.reserve(W);
        for (int wr : best_workers) worker_devs.push_back(devs[static_cast<size_t>(wr)]);
        LayerSplitInput worker_layer_in = in.layer_in;
        if (separate_head_helper) {
            worker_layer_in.head_bytes = 0ull;
        }
        out.layer_plan             = plan_layer_split(worker_devs, worker_layer_in);
        out.layer_plan.stage_ranks = best_workers;
        char buf[352];
        if (separate_head_helper) {
            std::snprintf(buf, sizeof buf,
                          "TP=%u+helper(head=gpu%d,heads=%u,experts=%u,shared_experts=replicated,head_tp=%s)",
                          W, devs[static_cast<size_t>(helper)].device_index, in.n_head, in.n_expert,
                          out.head_tp_status.c_str());
        } else {
            std::snprintf(buf, sizeof buf,
                          "TP=%u(workers,head=gpu%d,heads=%u,experts=%u,shared_experts=replicated,head_tp=%s)",
                          W, devs[static_cast<size_t>(best_workers[0])].device_index, in.n_head, in.n_expert,
                          out.head_tp_status.c_str());
        }
        out.summary = buf;
        return true;
    };

    auto compute_ep_aggregate_capacity = [&](int lead_r, bool &any_unbounded_out, uint64_t &lead_cap_out) -> uint64_t {
        any_unbounded_out = false;
        lead_cap_out      = in.n_expert;
        if (per_exp_bytes == 0ull) return in.n_expert;
        uint64_t agg_cap = 0ull;
        for (uint32_t d = 0u; d < n_dev; ++d) {
            if (!has_known_vram(devs[d])) {
                any_unbounded_out = true;
                if (static_cast<int>(d) == lead_r) lead_cap_out = in.n_expert;
                continue;
            }
            const uint64_t fixed = (static_cast<int>(d) == lead_r) ? in.dense_bytes_total : 0ull;
            const uint64_t room  = (devs[d].usable_vram > fixed) ? (devs[d].usable_vram - fixed) : 0ull;
            const uint64_t cap_d = room / per_exp_bytes;
            if (static_cast<int>(d) == lead_r) lead_cap_out = std::min<uint64_t>(cap_d, in.n_expert);
            agg_cap = checked_add_u64(agg_cap, cap_d);
        }
        return agg_cap;
    };

    auto build_lead_helper = [&]() -> MultiGpuPlan {
        MultiGpuPlan p{};
        p.topology                 = MultiGpuTopology::LeadHelper;
        p.is_homogeneous           = false;
        p.replicate_shared_experts = true;
        p.head_tp_enabled          = false;
        p.head_tp_guarded_by_dfly2 = false;
        p.head_tp_status           = "off(heterogeneous)";
        // P1-03: compute lead_helper split FIRST so lead_rank, helper_ranks, head owner,
        // memory budgets, expert placement, and summary agree on the exact same Lead device.
        p.lead_helper  = plan_lead_helper_split(devs, in.layer_in, in.module_id, in.ds4_rhelper_tp_override,
                                                in.allow_lm_head_on_lead);
        p.layer_plan   = p.lead_helper.layer_plan;
        p.lead_rank    = p.lead_helper.lead_rank;
        p.helper_ranks = p.lead_helper.helper_ranks;
        const int lead_r = p.lead_rank;

        // Derive bandwidth ratio purely from device capabilities (bw_gbps), never GPU names.
        p.bw_ratio_parts = compute_bw_ratio_parts(devs);
        const std::vector<double> sbw = sanitized_bw_weights(devs);
        double bw_sum = 0.0;
        for (double bw : sbw) bw_sum += bw;
        p.bw_weights.resize(n_dev);
        for (uint32_t d = 0; d < n_dev; ++d) p.bw_weights[d] = sbw[d] / bw_sum;
        double min_sbw = sbw[0], max_sbw = sbw[0];
        for (double bw : sbw) {
            min_sbw = std::min(min_sbw, bw);
            max_sbw = std::max(max_sbw, bw);
        }
        if (tp_vetoed_any) {
            p.tp_vetoed      = true;
            p.tp_veto_reason = tp_veto_reason_str;
        }

        // P1-01: keep asymmetric/weighted TP disabled for unsupported plug-in routes until a full
        // shared-group-boundary Q/KV/expert hand-off exists across upload, forward, and reduction.
        if (is_plugin_module) {
            p.asymmetric_tp               = false;
            p.weighted_tp_disabled_reason = "disabled(unsupported_plugin_route_no_shared_group_handoff)";
            // Asymmetric 2-GPU Hy4 Expert-Helper split: when one GPU is much faster (discrete card) and fits
            // all dense weights + KV + drafter + hot routed experts while the second large-memory GPU fits all
            // remaining cold routed experts, keep all dense/attention layers on the fast Lead GPU and execute
            // cold routed experts in-place on the Helper GPU in parallel (transferring only 4 KB/tok latents).
            // Default automatic activation is restricted to explicitly verified asymmetric pairs
            // (discrete RDNA gfx11/gfx12 lead + integrated unified gfx11/gfx12 helper, in either visible order);
            // other asymmetric pairs require explicit opt-in via MAYA_HY4_EXPERT_HELPER=1.
            const char *eh_env = std::getenv("MAYA_HY4_EXPERT_HELPER");
            const bool eh_explicit_off = (eh_env != nullptr && eh_env[0] == '0' && eh_env[1] == '\0');
            const bool eh_explicit_on  = (eh_env != nullptr && eh_env[0] == '1' && eh_env[1] == '\0');
            if (!eh_explicit_off && !in.repeatable && n_dev == 2u && in.module_id == "hy4" &&
                in.layer_in.manual_counts.empty() && p.helper_ranks.size() == 1u &&
                in.dense_bytes_total > 0ull && total_exp_bytes > 0ull) {
                const int eh_lead_r   = lead_r;
                const int eh_helper_r = p.helper_ranks[0];
                const auto &dl        = devs[static_cast<size_t>(eh_lead_r)];
                const auto &dh        = devs[static_cast<size_t>(eh_helper_r)];
                auto is_rdna_arch = [](const std::string &a) {
                    return a.rfind("gfx11", 0) == 0 || a.rfind("gfx12", 0) == 0;
                };
                const bool verified_pair = (!dl.integrated && dh.integrated &&
                                            is_rdna_arch(dl.arch) && is_rdna_arch(dh.arch));
                if (verified_pair || eh_explicit_on) {
                    const double bw_ratio     = dl.bw_gbps / std::max(1.0, dh.bw_gbps);
                    const uint64_t dfly_need  = in.dfly2_active ? (1536ull << 20) : (512ull << 20);
                    const uint64_t lead_floor = 4096ull << 20;
                    const uint64_t helper_pad = 2048ull << 20;
                    const bool sum_ok =
                        (in.dense_bytes_total <= UINT64_MAX - dfly_need) &&
                        (in.dense_bytes_total + dfly_need <= UINT64_MAX - lead_floor) &&
                        (in.dense_bytes_total <= UINT64_MAX - total_exp_bytes);
                    if (sum_ok) {
                        const uint64_t lead_min = in.dense_bytes_total + dfly_need + lead_floor;
                        const bool whole_exceeds_lead = (dl.usable_vram > 0ull) &&
                                                        (in.dense_bytes_total + total_exp_bytes > dl.usable_vram);
                        if (bw_ratio >= 1.5 && whole_exceeds_lead && dl.usable_vram >= lead_min && dh.usable_vram > helper_pad) {
                            const uint64_t lead_hot_est = dl.usable_vram - lead_min;
                            const uint64_t cold_est = (total_exp_bytes > lead_hot_est) ? (total_exp_bytes - lead_hot_est) : 0ull;
                            if (cold_est <= dh.usable_vram - helper_pad) {
                                p.hy4_expert_helper            = true;
                                p.hy4_predecessor_lead_helper  = p.lead_helper;
                                p.hy4_predecessor_layer_plan   = p.layer_plan;
                                p.lead_rank                    = eh_lead_r;
                                p.helper_ranks                 = {eh_helper_r};
                                p.lead_helper.active           = true;
                                p.lead_helper.lead_rank        = eh_lead_r;
                                p.lead_helper.helper_ranks     = {eh_helper_r};
                                p.lead_helper.stage_order      = {eh_lead_r};
                                p.lead_helper.lm_head_on_lead  = true;
                                p.layer_plan.tp.devices        = 1u;
                                p.layer_plan.tp.total          = in.layer_in.n_layer;
                                p.layer_plan.tp.shards         = {maya::multigpu::tp_shard{0u, 0u, in.layer_in.n_layer}};
                                p.layer_plan.stage_ranks       = {eh_lead_r};
                                p.layer_plan.stage_bytes       = {dl.usable_vram};
                                p.layer_plan.fits_vram         = {true};
                                char buf[256];
                                std::snprintf(buf, sizeof buf,
                                              "hy4-expert-helper(lead=gpu%d[%uL dense+kv+hot-exp,%.0fGB/s],helper=gpu%d[cold-exp,%.0fGB/s])",
                                              dl.device_index, in.layer_in.n_layer, dl.bw_gbps, dh.device_index, dh.bw_gbps);
                                p.layer_plan.summary  = buf;
                                p.lead_helper.summary = buf;
                                p.summary             = buf;
                                return p;
                            }
                        }
                    }
                }
            }
            p.summary                     = p.lead_helper.summary.empty()
                                                ? ("lead-helper(" + p.layer_plan.summary + ")")
                                                : p.lead_helper.summary;
            return p;
        }

        p.asymmetric_tp = (max_sbw > 1.25 * min_sbw);
        if (in.n_kv_head > 0u) {
            p.kv_tp = plan_bw_weighted_tp(devs, in.n_kv_head, 1u);
        }
        if (in.n_head > 0u) {
            const uint64_t q_align =
                (in.n_kv_head > 0u && (in.n_head % in.n_kv_head) == 0u) ? (in.n_head / in.n_kv_head) : 1u;
            p.head_tp = plan_bw_weighted_tp(devs, in.n_head, q_align);
        }
        if (in.n_expert > 0u) {
            bool any_unbounded = false;
            uint64_t lead_cap  = in.n_expert;
            const uint64_t agg_cap = compute_ep_aggregate_capacity(lead_r, any_unbounded, lead_cap);
            const bool ep_fits_all = any_unbounded || agg_cap >= static_cast<uint64_t>(in.n_expert);
            if (ep_fits_all) {
                p.expert_ep = plan_bw_weighted_ep(devs, in.n_expert, per_exp_bytes, in.dense_bytes_total, lead_r);
                uint32_t lc = 0u;
                for (uint32_t ow : p.expert_ep.owner) {
                    if (ow == static_cast<uint32_t>(lead_r)) ++lc;
                }
                p.lead_experts     = lc;
                p.ep_spill_experts = 0u;
            } else {
                // P1-06: NEVER pass zero expert/dense bytes to plan_bw_weighted_ep (which disables
                // cap checks and over-commits capped ranks). Leave expert_ep empty and report the
                // explicit spill count + cap-respecting lead residency.
                p.expert_ep        = maya::multigpu::ep_plan{};
                p.lead_experts     = static_cast<uint32_t>(lead_cap);
                p.ep_spill_experts = static_cast<uint32_t>(static_cast<uint64_t>(in.n_expert) - agg_cap);
            }
        }
        std::string ratio_str;
        if (p.asymmetric_tp && p.bw_ratio_parts.size() >= 2u) {
            ratio_str = ",asym_bw=";
            for (size_t i = 0; i < p.bw_ratio_parts.size(); ++i) {
                if (i > 0u) ratio_str += ":";
                ratio_str += std::to_string(p.bw_ratio_parts[i]);
            }
        }
        std::string spill_str;
        if (p.ep_spill_experts > 0u) {
            spill_str = ",spill=" + std::to_string(p.ep_spill_experts);
        }
        char buf[352];
        std::snprintf(buf, sizeof buf, "lead-helper(lead=gpu%d:%u/%u_exps,helpers=%zu,head=%s%s%s)",
                      devs[static_cast<size_t>(lead_r)].device_index, p.lead_experts, in.n_expert,
                      p.helper_ranks.size(), p.lead_helper.lm_head_on_lead ? "lead" : "tail", ratio_str.c_str(),
                      spill_str.c_str());
        p.summary = buf;
        return p;
    };

    auto build_ds4_tp_groups = [&](std::vector<TpStageGroup> ds4_groups) -> MultiGpuPlan {
        MultiGpuPlan p{};
        const bool single_tp_group = (ds4_groups.size() == 1u && ds4_groups[0].ranks.size() >= 2u);
        p.topology                 = single_tp_group ? MultiGpuTopology::TensorParallel : MultiGpuTopology::LeadHelper;
        p.is_homogeneous           = is_homogeneous;
        p.replicate_shared_experts = true;
        const HeadTpDecision hdec  = evaluate_head_tp_policy(
            single_tp_group && is_homogeneous, n_dev, in.n_vocab, in.allow_head_tp, in.dfly2_active,
            in.dfly2_own_lm_head);
        p.head_tp_enabled          = hdec.enabled;
        p.head_tp_guarded_by_dfly2 = hdec.guarded_by_dfly2;
        p.head_tp_status           = hdec.status;
        p.vocab_head_tp            = hdec.vocab_plan;
        p.lead_rank                = ds4_groups[0].ranks[0];
        for (uint32_t d = 0; d < n_dev; ++d) {
            if (static_cast<int>(d) != p.lead_rank) p.helper_ranks.push_back(static_cast<int>(d));
        }
        if (single_tp_group) {
            p.tp_worker_ranks = ds4_groups[0].ranks;
        }
        const uint32_t max_tp = [&]() {
            uint32_t m = 1u;
            for (const auto &g : ds4_groups) m = std::max<uint32_t>(m, static_cast<uint32_t>(g.ranks.size()));
            return m;
        }();
        if (in.n_head > 0u) p.head_tp = maya::multigpu::plan_uneven_tp(max_tp, in.n_head);
        if (in.n_kv_head > 0u) p.kv_tp = maya::multigpu::plan_uneven_tp(max_tp, in.n_kv_head);
        p.layer_plan               = plan_layer_split(devs, in.layer_in);
        p.lead_helper.active       = !single_tp_group;
        p.lead_helper.lead_rank    = p.lead_rank;
        p.lead_helper.helper_ranks = p.helper_ranks;
        p.lead_helper.lm_head_on_lead = (!single_tp_group && ds4_groups[0].holds_head);
        p.tp_stage_groups          = std::move(ds4_groups);

        std::string desc = "ds4-tp-groups(";
        for (size_t s = 0; s < p.tp_stage_groups.size(); ++s) {
            if (s > 0u) desc += " -> ";
            const auto &g = p.tp_stage_groups[s];
            desc += "S" + std::to_string(s) + ":TP" + std::to_string(g.ranks.size()) + "[";
            for (size_t i = 0; i < g.ranks.size(); ++i) {
                if (i > 0u) desc += "+";
                desc += "gpu" + std::to_string(devs[static_cast<size_t>(g.ranks[i])].device_index);
            }
            desc += "]:" + std::to_string(g.layer_begin) + ".." + std::to_string(g.layer_end);
            if (g.holds_head) desc += "(head)";
        }
        desc += ")";
        p.summary = desc;
        p.lead_helper.summary = desc;
        return p;
    };

    // P1-03: align preliminary LeadHelper fit check with the exact selected_lead_rank and head owner.
    auto lead_helper_prelim_fits = [&]() -> bool {
        if (is_homogeneous || in.n_expert < n_dev) return false;
        const DeviceBudget &ldev = devs[static_cast<size_t>(selected_lead_rank)];
        if (is_plugin_module) {
            const uint64_t g0_b = in.layer_in.layer_bytes.empty() ? 0ull : in.layer_in.layer_bytes[0];
            return !has_known_vram(ldev) || checked_add_u64(in.layer_in.embed_bytes, g0_b) <= ldev.usable_vram;
        }
        if (has_known_vram(ldev) && checked_add_u64(in.dense_bytes_total, per_exp_bytes) > ldev.usable_vram) {
            return false;
        }
        // P1-06: on aggregate shortage, build_lead_helper emits an explicit spill assignment
        // (ep_spill_experts > 0, cap-respecting lead_experts, empty expert_ep) rather than
        // passing zero bytes into plan_bw_weighted_ep.
        return true;
    };

    std::vector<int> all_ranks(n_dev);
    for (uint32_t d = 0u; d < n_dev; ++d) all_ranks[d] = static_cast<int>(d);

    auto full_tp_owners_fit = [&]() -> bool {
        const HeadTpDecision hdec = evaluate_head_tp_policy(
            is_homogeneous, n_dev, in.n_vocab, in.allow_head_tp, in.dfly2_active, in.dfly2_own_lm_head);
        // P1-03 / P1-06: charge full head_bytes to worker 0 whenever the route executes the unsharded
        // head on worker 0 (glm53, hy4, ds4, or heterogeneous forced TP) instead of sharded head_tp.
        const bool worker_executes_head_tp =
            hdec.enabled && (in.module_id == "nemochonk" || in.module_id == "qwen4moe" || in.module_id.empty());
        return tp_owners_fit(all_ranks, /*head_helper=*/-1, worker_executes_head_tp);
    };

    const bool explicit_ds4_rh = is_explicit_ds4_rhelper(in);
    if (mode == "tp") {
        if (!tp_in_scope) {
            throw std::invalid_argument("multi-gpu: TP is restricted to in-scope models (qwen4moe, ik2, nemochonk, glm53, ds4, hy4)");
        }
        // P1-03: handle forced "tp" + explicit DS4 routed_helper_degree consistently with auto/lead-helper.
        if (explicit_ds4_rh) {
            return finalize_plan_meta(build_lead_helper());
        }
        if (in.module_id == "ds4") {
            auto ds4_g = plan_ds4_tp_stage_groups(devs, in);
            if (!ds4_g.empty()) return finalize_plan_meta(build_ds4_tp_groups(std::move(ds4_g)));
        }
        if (try_build_tp_with_helper()) {
            return finalize_plan_meta(std::move(out));
        }
        // P1-06: run final per-owner VRAM fit checks for forced TP as well as auto TP!
        if (check_tp_eligible(n_dev)) {
            if (full_tp_owners_fit()) {
                return finalize_plan_meta(build_tp());
            }
            tp_vetoed_any      = true;
            tp_veto_reason_str = "vram_overflow(tp=" + std::to_string(n_dev) + ")";
        }
        // R1 veto-clean fallback when pre-allocation TP eligibility or per-owner fit vetoes the requested degree:
        // never return an ineligible or over-committed TP plan that would allocate orphan communicators.
        if (lead_helper_prelim_fits()) {
            return finalize_plan_meta(build_lead_helper());
        }
        out.topology       = MultiGpuTopology::Pipeline;
        out.layer_plan     = plan_layer_split(devs, in.layer_in);
        out.tp_vetoed      = true;
        out.tp_veto_reason = tp_veto_reason_str;
        out.head_tp_status = "off(tp-vetoed)";
        out.summary        = "pipeline(" + out.layer_plan.summary + ")";
        return finalize_plan_meta(std::move(out));
    }
    if (mode == "lead-helper") {
        if (in.module_id == "ds4" && !explicit_ds4_rh) {
            auto ds4_g = plan_ds4_tp_stage_groups(devs, in);
            if (ds4_g.size() >= 2u) return finalize_plan_meta(build_ds4_tp_groups(std::move(ds4_g)));
        }
        return finalize_plan_meta(build_lead_helper());
    }

    // Auto selection:
    //   - P1-03: explicit DS4 routed-helper override routes directly to LeadHelper with ds4_rhelper_tp.
    if (explicit_ds4_rh) {
        return finalize_plan_meta(build_lead_helper());
    }
    //   - DS4 with homogeneous TP groups (e.g. Lead GPU 0 + 2x TP4 on 9 GPUs, or 1x TP4 on 4 GPUs) ->
    //     multi-stage TP groups with intra-layer TP & P2P BF16 AllReduce.
    if (in.module_id == "ds4") {
        auto ds4_g = plan_ds4_tp_stage_groups(devs, in);
        if (!ds4_g.empty()) {
            return finalize_plan_meta(build_ds4_tp_groups(std::move(ds4_g)));
        }
    }
    //   - Homogeneous multi-GPU (TP=2/3/4/8) -> TensorParallel when heads/experts shard cleanly,
    //     pre-allocation eligibility (R1) passes, and all fixed + sharded charges fit per owner.
    //   - Heterogeneous multi-GPU with a homogeneous worker subgroup -> TensorParallel on workers
    //     (with dedicated Lead head helper for HY4, or full head charged to worker 0 for non-HY4).
    //   - Asymmetric multi-GPU -> LeadHelper when lead/head owner fits cleanly.
    //   - Otherwise -> Pipeline layer split.
    if (tp_in_scope && is_homogeneous && n_dev <= 8u &&
        (in.n_expert >= n_dev || in.n_head >= n_dev)) {
        if (full_tp_owners_fit() && check_tp_eligible(n_dev)) {
            return finalize_plan_meta(build_tp());
        }
    }
    if (try_build_tp_with_helper()) {
        return finalize_plan_meta(std::move(out));
    }
    if (lead_helper_prelim_fits()) {
        return finalize_plan_meta(build_lead_helper());
    }

    out.topology       = MultiGpuTopology::Pipeline;
    out.layer_plan     = plan_layer_split(devs, in.layer_in);
    out.tp_vetoed      = tp_vetoed_any;
    out.tp_veto_reason = tp_veto_reason_str;
    out.head_tp_status = tp_vetoed_any ? "off(tp-vetoed)" : "off(pipeline)";
    out.summary        = "pipeline(" + out.layer_plan.summary + ")";
    return finalize_plan_meta(std::move(out));
}

}  // namespace maya::exec
