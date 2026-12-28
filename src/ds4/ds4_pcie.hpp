// src/ds4/ds4_pcie.hpp - the decode path's PCIe lane for maya-ds4 (the host side's arithmetic; ds4_model.cu runs it).
//
// A decoded token's routed experts that VRAM does not hold were all computed by the CPU lane.  As GLM's maya does
// (glm_fast_path.cu's lane_plan), some of them can instead be read into pinned memory, copied over PCIe into a few
// staging slots of the GPU and computed there by the same expert kernels as the VRAM ones - while the CPU lane computes
// the rest - so the two lanes finish together.  Which ones is decided per request from this PC's measured costs: the
// CPU lane's time an expert of the layer's format (at its thread count), the stream lane's (the read into pinned
// memory and the copy), the GPU's time an expert after the wait, and a read from the disk for experts not in RAM.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace maya::ds4::pcie {

/// One format class's measured times on this PC (ms): the CPU lane's an expert and a call; the stream lane's an expert
/// (its read into pinned memory and its copy to the GPU) and a request (the wait for the copies); the GPU's an expert
/// streamed (its gate / up and down after the wait); a read of one expert from the disk (not in RAM).
struct Costs {
    double c = 0, oc = 0, p = 0, op = 0, g = 0, disk = 0;
    bool ok() const { return c > 0 && p > 0; }
};

/// The time a request takes with the picks in `mask` streamed and the rest on the CPU lane: the slower lane, then the
/// streamed experts on the GPU.  Bit i of `cold`: pick i is not in RAM (both lanes read it from the disk first; the
/// stream lane's copy of it overlaps the read but the last part).
inline double split_time(const Costs& k, int n, unsigned cold, unsigned mask) {
    double tc = 0, tp = 0;
    int s = 0;
    for (int i = 0; i < n; ++i) {
        const bool cd = ((cold >> i) & 1u) != 0;
        if ((mask >> i) & 1u) {
            tp += cd ? k.disk + k.p / 3.0 : k.p;
            ++s;
        } else {
            tc += k.c + (cd ? k.disk : 0.0);
        }
    }
    if (s < n) tc += k.oc;
    if (s > 0) tp += k.op;
    return std::fmax(tc, tp) + k.g * s;
}

/// The split of n picks (n <= 8): the set of them the stream lane takes - at most max_s (its staging slots) - that
/// minimises split_time; a tie keeps the fewer streamed (then the lower mask).  Returns the mask; *t its time.
inline unsigned split(const Costs& k, int n, unsigned cold, int max_s, double* t = nullptr) {
    unsigned best = 0;
    double bt = split_time(k, n, cold, 0u);
    int bs = 0;
    if (k.ok() && max_s > 0)
        for (unsigned m = 1; m < (1u << n); ++m) {
            int s = 0;
            for (unsigned v = m; v != 0; v &= v - 1) ++s;
            if (s > max_s) continue;
            const double tm = split_time(k, n, cold, m);
            if (tm < bt - 1e-9 || (tm <= bt + 1e-9 && s < bs)) {
                best = m;
                bt = tm;
                bs = s;
            }
        }
    if (t != nullptr) *t = bt;
    return best;
}

/// How many of n warm picks the split streams, for n = 0..8 ("0 0 1 1 2 2 3 3 4": the log's table)
inline std::string table(const Costs& k, int max_s, int n_max = 8) {
    std::string s;
    for (int n = 0; n <= n_max; ++n) {
        const unsigned m = split(k, n, 0u, max_s);
        int c = 0;
        for (unsigned v = m; v != 0; v &= v - 1) ++c;
        s += (n ? " " : "") + std::to_string(c);
    }
    return s;
}

/// Whether the split streams anything for some n <= n_max picks, all of them warm or all cold.  cold_possible false:
/// no pick can be cold (every expert of the class is in VRAM or in the RAM tier: --mmap-experts off, or auto with
/// all of them copied), so the warm case alone decides - else splitting two disk reads between the lanes, which
/// always pays, kept the one-GPU path on where nothing ever streamed (#551)
inline bool streams_any(const Costs& k, int max_s, int n_max, bool cold_possible = true) {
    for (int n = 1; n <= n_max && n <= 8; ++n)
        if (split(k, n, 0u, max_s) != 0u || (cold_possible && split(k, n, (1u << n) - 1u, max_s) != 0u)) return true;
    return false;
}

/// Whether decode's checks (LaneAB: warm requests, cold ones) still let a class stream: one not measured slower yet -
/// the cold kind only where a pick can be cold (a kind that never comes is never measured: it kept the lane on, #551)
inline bool verdicts_allow(int warm, int cold, bool cold_possible) {
    return warm >= 0 || (cold_possible && cold >= 0);
}

/// Decode's checks of streaming (LaneAB over one layer's lanes, TokAB over whole steps): one window's gain (1 - the
/// split's time / the CPU lane's alone) into the verdict - 1: it keeps streaming, -1: off (the times file keeps that),
/// 0: still measuring.  The first window only warms up.  Streaming is the choice being measured, and a tie keeps it:
/// only a split measured 3% slower twice in a row turns it off; twice in a row not slower (faster, or within 3%)
/// keeps it, and so does a check still undecided after 9 windows.  (Ties went the other way - 3% faster or off - and an
/// RTX 3090 that measured +0.1% had streaming written off, and the next start turned off more than was measured; every
/// later start kept it: #697)
/// tie_keeps false: the rule before #697 - 3% faster twice in a row keeps streaming, anything else twice in a row (a
/// tie included) or undecided after 9 windows turns it off.  A layer split (several GPUs) takes that rule (#956: on
/// 2x RTX A4000 and 4x RTX 3090 the whole-step check measured ties while a start with the lane off decoded 4-5%
/// faster - the lane's cost when nothing much streams falls on both of the check's turns, so it reads as a tie); one
/// GPU keeps #697's
inline int ab_window(int& wins, int& good, int& bad, double gain, bool tie_keeps = true) {
    if (++wins == 1) return 0;
    if (tie_keeps ? gain <= -0.03 : gain < 0.03) {
        good = 0;
        if (++bad >= 2) return -1;
    } else {
        bad = 0;
        if (++good >= 2) return 1;
    }
    return wins >= 9 ? (tie_keeps ? 1 : -1) : 0;
}

/// Whether the one-GPU decode path (landings, its recent slots, verify windows streamed) stays on after the lane's
/// timing (#920).  streams: some layer's split streams for some request, warm or cold; warm: some class streams a pick
/// count with every pick in RAM (and decode's warm check has not measured it slower); held / cpu_lane: the CPU lane's
/// experts copied into RAM / all of them.  Where the copies hold at least half of them (cold picks a minority), a split
/// of disk reads alone does not pay for the recent slots' VRAM - the path needs a warm stream; where most are read in
/// place, any stream keeps it, as before
inline bool one_gpu_keep(bool streams, bool warm, long long held, long long cpu_lane) {
    const bool copies_most = cpu_lane > 0 && 2 * held >= cpu_lane;
    return streams && (warm || !copies_most);
}

/// The pre-placement allocation always follows the persisted baseline decision; experimental ZC settings cannot
/// override it and thereby change expert placement. Forced routing keeps its existing explicit override.
inline bool baseline_lane_off(const std::string& forced, const std::string& persisted) {
    return forced.empty() && persisted == "off";
}

/// Whether a negative single-token whole-step verdict (TokAB) should preserve the device's PCIe lane for zero-copy
/// verify-window streaming (writing "<scope> | tok_ab" = "off" instead of disabling "<scope> | lane"). Matches
/// lane_take_win(), which ignores tok_ab.verdict < 0 when ln_zc is active, and prevents a temporary DS4_STREAM_WIN=0
/// run on a one-GPU zero-copy setup from poisoning normal restarts.
inline bool tok_ab_keeps_lane(bool ln_win, bool ln_zc, bool dev_has_win, bool ln_one = false, int win_env = -1) {
    return (ln_win || (ln_one && win_env == 0)) && ln_zc && dev_has_win;
}

/// Whether a persisted single-token TokAB "off" verdict applies on startup (bypassed by DS4_STREAM_FORCE).
inline bool tok_ab_persisted_off(const std::string& forced, const std::string& persisted) {
    return forced.empty() && persisted == "off";
}

/// Whether startup restoration of a persisted TokAB "off" verdict should also persist "<scope> | lane" = "off" so the
/// next start reclaims staging VRAM. Only when zero-copy verify windows no longer keep the lane, the one-GPU path is
/// off (e.g., after one_gpu_plan wrote "| one" = "off"), and neither DS4_STREAM_WIN nor DS4_STREAM_ZC is overridden.
inline bool tok_ab_reclaim_lane(bool keep_lane, bool ln_one, int win_env, int zc_env) {
    return !keep_lane && !ln_one && win_env < 0 && zc_env < 0;
}

/// ZC-all becomes usable only after the copies and their pinning actually exist. An empty/all-zero slot table, an
/// explicit forced route, and the hold-for-tests mode are all inert, including for the subordinate no-wait setting.
inline bool zc_all_usable(bool requested, bool forced, bool hold, bool zc, const std::vector<char>& pinned_slots) {
    return requested && !forced && !hold && zc &&
           std::any_of(pinned_slots.begin(), pinned_slots.end(), [](char v) { return v != 0; });
}

/// Whether a streamed expert may land directly in a layer's recent VRAM slot (#1752): on a direct-reading
/// (integrated) device stream_fetch_kernel runs with copy=0 and never copies weights into the landing slot, so
/// reserving one would let rc_tick publish unwritten VRAM. Refuse before any slot is reserved.
inline bool land_allowed(bool ln_land, int rc_n, int nm, int e, int sw_in, bool lend_held, bool dev_direct) {
    return ln_land && rc_n > 0 && nm == 1 && e != sw_in && !lend_held && !dev_direct;
}

/// Whether an integrated device may use direct-read (copy=0) streaming (#1752): non-contiguous zero-copy / pinned
/// ExpertStore matrix pointers require copy=1 to assemble into a staging slot, so direct mode is disallowed whenever
/// zero-copy or pinned store is active.
inline bool direct_allowed(bool integrated, bool has_host_dev, bool zc_active, bool store_pinned) {
    return integrated && has_host_dev && !zc_active && !store_pinned;
}

/// The times file (DS4_LANE_CAL, by default <pack>/lane-times.txt): a line a key, "key<TAB>values".  get: the values
/// of `key` (empty: none); put: key's line replaced by vals (empty vals: dropped), through a temporary file.
inline std::string cal_get(const std::string& file, const std::string& key) {
    std::string out;
    if (FILE* f = std::fopen(file.c_str(), "r")) {
        char line[4096];
        while (std::fgets(line, sizeof line, f)) {
            const char* tab = std::strrchr(line, '\t');
            if (tab == nullptr || std::string(line, (size_t) (tab - line)) != key) continue;
            out = tab + 1;
            while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) out.pop_back();
        }
        std::fclose(f);
    }
    return out;
}
template <class Replace>
inline void cal_put(const std::string& file, const std::string& key, const std::string& vals, Replace replace) {
    std::string keep;
    if (FILE* f = std::fopen(file.c_str(), "r")) {
        char line[4096];
        while (std::fgets(line, sizeof line, f)) {
            const char* tab = std::strrchr(line, '\t');
            if (tab == nullptr || std::string(line, (size_t) (tab - line)) != key) keep += line;
        }
        std::fclose(f);
    }
    if (!vals.empty()) keep += key + "\t" + vals + "\n";
    const std::string tmp = file + ".tmp";
    if (FILE* f = std::fopen(tmp.c_str(), "w")) {
        const bool ok = std::fputs(keep.c_str(), f) >= 0;
        if (std::fclose(f) == 0 && ok && replace(tmp, file)) return;
        std::remove(tmp.c_str());
    }
}

}  // namespace maya::ds4::pcie
