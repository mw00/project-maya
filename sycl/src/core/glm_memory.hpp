#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>
#include <cmath>

namespace maya::core::glmfast {

// The all-resident launch skip (MAYA_GLM_RESIDENT_SKIP; the complete pool was here too until v1.1.35): on by
// default on AMD, where the Strix / Gorgon Halo APUs hold every expert (measured there); an NVIDIA build launches
// every route's kernels unless the setting is 1.  The setting, when given, wins either way.
inline bool on_by_default_on_amd(const char* env) {
    if (const char* v = std::getenv(env)) return std::atoi(v) != 0;
#if defined(MAYA_USE_HIP)
    return true;
#else
    return false;
#endif
}
// The complete pool (MAYA_GLM_COMPLETE_POOL): on by default on every GPU since v1.1.35 - it is taken only where
// the budget holds every expert, the spares and the prompt path's tail (complete_pool_slots), so the capped pool
// stays wherever it is needed.  NVIDIA kept the capped pool before, even where the budget held a complete one: a long
// prompt's borrow then evicted ~270 residents a layer for good and the CPU lane ran the decode's misses (#474: 4x A100,
// 33 tok/s instead of 83).  The setting, when given, wins either way (0: the capped pool, for A/B).
inline bool complete_pool_on() {
    if (const char* v = std::getenv("MAYA_GLM_COMPLETE_POOL")) return std::atoi(v) != 0;
    return true;
}
// ... and the other way round: on by default on NVIDIA, off on AMD unless the setting is 1
inline bool off_by_default_on_amd(const char* env) {
    if (const char* v = std::getenv(env)) return std::atoi(v) != 0;
#if defined(MAYA_USE_HIP)
    return false;
#else
    return true;
#endif
}
// MAYA_GLM_GROUP_EXPERTS=1: the batched rows' routed experts each run once for all the rows of a group (glm_rows.cu)
inline bool group_experts_on() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_GROUP_EXPERTS");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}
// MAYA_GLM_SKIP_EMPTY=1: the batched rows leave out the launches their routes have no work for (glm_rows.cu)
inline bool skip_empty_on() {
    static const bool on = [] {
        const char* v = std::getenv("MAYA_GLM_SKIP_EMPTY");
        return v != nullptr && std::atoi(v) != 0;
    }();
    return on;
}

// All inputs are bytes. On an APU the GPU pool and pinned host allocations spend
// the same physical memory; the runtime's GTT/carve-out size is not free RAM.
inline size_t expert_pool_budget(bool unified, size_t device_free, size_t ram_available,
                                size_t reserve, size_t ram_headroom, size_t expert_bytes) {
    if (!unified) return device_free > reserve ? device_free - reserve : 0;
    const size_t room = ram_available > ram_headroom ? ram_available - ram_headroom : 0;
    return std::min(expert_bytes, room > reserve ? room - reserve : 0);
}

// The VRAM kept free beside a discrete card's expert pool: the reserve, except on a small card where the default
// one would leave the pool short of its floor (a route's experts and the spares in every layer) - there an automatic
// budget lowers it to what leaves exactly the floor, down to `small`.  A reserve set by hand, a fixed budget
// (--expert-cache N) and a card short even at `small` keep it.  {reserve, lowered}
inline std::pair<size_t, bool> pool_reserve(size_t device_free, size_t reserve, bool given, bool fixed, size_t floor,
                                            size_t small) {
    if (given || fixed || device_free >= reserve + floor || device_free < floor + small) return {reserve, false};
    return {device_free - floor, true};
}

// What the "no room for the expert pool" error says about a reserve set by hand (#899): a smaller one is named only
// where it can make the room - the pool's budget measured more than 0 and what is short fits in the reserve.  A budget
// of 0 means the free VRAM read was no more than the reserve: something else holds the VRAM, and a smaller reserve
// only moves that figure.  A default reserve is not named (the start already lowers it where that helps).
enum class ReserveHint { none, smaller, budget_zero, short_beyond };
inline ReserveHint reserve_hint(bool given, size_t budget, size_t short_bytes, size_t reserve) {
    if (!given) return ReserveHint::none;
    if (budget == 0) return ReserveHint::budget_zero;
    return short_bytes <= reserve ? ReserveHint::smaller : ReserveHint::short_beyond;
}

// The check of a written budget: the bytes it gives back once `have` of the `asked` bytes were allocated and touched
// and `free_after` was read - what the driver refused, plus what the reserve is short by and 64 MiB.  A read of
// nearly nothing free (under 16 MiB) only says "at least": the first two give back 1 GiB each, later ones a quarter.
inline size_t pool_give_back(size_t asked, size_t have, size_t free_after, size_t reserve, int& zero_reads) {
    constexpr size_t kSlack = size_t{64} << 20, kGiB = size_t{1} << 30;
    size_t give = asked > have ? asked - have : 0;
    if (free_after + kSlack < reserve) {
        size_t g = reserve - free_after + kSlack;
        if (free_after < (size_t{16} << 20)) g = std::max(g, ++zero_reads <= 2 ? kGiB : asked / 4);
        give += g;
    }
    return std::min(give, asked);
}

// The written budget's frees, back as free VRAM (#899).  On Linux HIP (two RX 9070s) the free figure read right after
// the check freed its pieces still counted them as in use - the card's free VRAM less the reserve, all of it - so the
// pool sized next found 0 slots a layer while the split had planned 74.  `read` gives the free VRAM now, `pause` waits
// a little between reads: the figure is read until it is back within `slack` of `free_before` (the free VRAM read
// before the budget was written), at most `max_polls` pauses.  Returns the last read; `polls` the pauses it took.
template <class Read, class Pause>
inline size_t await_check_frees(size_t free_before, size_t slack, int max_polls, Read&& read, Pause&& pause,
                                int& polls) {
    polls = 0;
    size_t fr = read();
    while (fr + slack < free_before && polls < max_polls) {
        pause();
        ++polls;
        fr = read();
    }
    return fr;
}

inline bool minimal_ram_tier(bool unified, bool all_experts_fit, bool explicit_budget) {
    return unified && all_experts_fit && !explicit_budget;
}

inline bool full_unified_pool(bool unified, int slots, int experts) {
    return unified && slots >= experts;
}

// A COMPLETE pool: a layer's main slots (the lendable tail aside) hold every expert AND the spares - the Windows APU's
// carve-out, a big card, a split over many GPUs.  Nothing is ever evicted there (a spare always finds a free slot), the
// prompt path borrows only the tail beyond them, and the decode never misses.
inline bool complete_pool(int main_slots, int experts, int spares) {
    return main_slots >= experts + spares;
}

// A unified-memory host's complete pool: its budget is RAM's (MemAvailable less the headroom and the reserve), so where
// that holds every expert, the spares and the prompt path's tail the pool is the complete one too - short of it, the
// experts' bytes exactly, as before.  An AMD APU under Linux; CUDA's unified hosts keep the exact pool.
inline bool unified_complete_pool() {
#if defined(MAYA_USE_HIP) && !defined(_WIN32)
    return true;
#else
    return false;
#endif
}

// The slots a layer gets where the budget (avail bytes; stride_sum: one slot in every MoE layer) holds a complete pool
// plus the lendable tail - every expert, the spares and `tail` slots - else 0 (the pool is sized from the budget)
inline int complete_pool_slots(size_t avail, size_t stride_sum, int experts, int spares, int tail) {
    const size_t per = (size_t) std::max(0, experts + spares + std::max(0, tail));
    return stride_sum > 0 && experts > 0 && avail / stride_sum >= per ? (int) per : 0;
}

// Windows' commit on an APU: Windows charges every allocation of an integrated GPU to its commit (RAM + page file),
// though it does not count the carve-out as RAM (DeepSeek's engine measured it on a Radeon 8065S: src/ds4/ds4_model.cu,
// commit_room).  The other programs keep max(8 GiB, 10% of the RAM) of it, as there.
inline size_t commit_margin(size_t ram_total) {
    return std::max(size_t{8} << 30, ram_total / 10);
}
// The expert pool's budget within what Windows can still commit (commit_avail) beside that margin - never below its
// floor (a route's experts and the spares in every layer: the least a decode runs with), nor above `budget`.  `all`:
// the most the pool can ever take (0: no such bound).  {the budget, the bytes of experts that keeps off the GPU}
inline std::pair<size_t, size_t> commit_pool_cap(size_t budget, size_t floor, size_t all, size_t commit_avail,
                                                 size_t ram_total) {
    const size_t margin = commit_margin(ram_total);
    const size_t room = commit_avail > margin ? commit_avail - margin : 0;
    const size_t cap = std::min(budget, std::max(room, floor));
    const size_t top = all > 0 ? all : budget;
    return {cap, std::min(budget, top) - std::min(cap, top)};
}
// The page file (GiB, rounded up) that holds `kept` bytes more: today's - the commit limit less the RAM - and those
inline size_t pagefile_hint_gib(size_t commit_limit, size_t ram_total, size_t kept) {
    const size_t pf = commit_limit > ram_total ? commit_limit - ram_total : 0;
    return (pf + kept + (size_t{1} << 30) - 1) >> 30;
}

// The slots the warm-up fills: every expert where a unified pool holds them all, else all but the spares - and never
// more than there are experts (a complete pool has more slots than experts: the warm-up's order lists each once)
inline int warm_pool_slots(bool unified, int slots, int experts, int spares) {
    return full_unified_pool(unified, slots, experts) ? experts : std::min(experts, std::max(0, slots - spares));
}

// Ordinary tiers and staging-only APU tiers retain their existing sizing policy.
inline bool balanced_resident_ram(bool requested, bool resident, bool staging_only) {
    return requested && resident && !staging_only;
}

// Reserve each class's mandatory slots before spending anything on optional slack.
// Failure leaves slots untouched. Counts must fit RamClass::n (int), and every
// multiplication is bounded by the remaining byte budget before it is performed.
inline bool ram_class_plan(uint64_t budget, const std::vector<size_t>& stride,
                           const std::vector<int64_t>& required, const std::vector<int64_t>& preferred,
                           std::vector<int64_t>& slots) {
    if (stride.size() != required.size() || stride.size() != preferred.size()) return false;
    std::vector<int64_t> plan(required);
    uint64_t left = budget;
    long double optional_bytes = 0;
    for (size_t c = 0; c < stride.size(); ++c) {
        if (!stride[c] || required[c] < 0 || preferred[c] < required[c] ||
            preferred[c] > std::numeric_limits<int>::max()) return false;
        if ((uint64_t) required[c] > left / stride[c]) return false;
        left -= (uint64_t) required[c] * stride[c];
        optional_bytes += (long double) (preferred[c] - required[c]) * stride[c];
    }
    const uint64_t extra_budget = left;
    if (optional_bytes > 0) {
        for (size_t c = 0; c < stride.size(); ++c) {
            const int64_t room = preferred[c] - required[c];
            const long double share = (long double) extra_budget * room / optional_bytes;
            const uint64_t extra = std::min<uint64_t>((uint64_t) std::min<long double>(room, share),
                                                       left / stride[c]);
            plan[c] += (int64_t) extra;
            left -= extra * stride[c];
        }
    }
    // Spend rounding residue without violating any cap or the byte budget.
    for (size_t c = 0; c < stride.size(); ++c) {
        const uint64_t extra = std::min<uint64_t>((uint64_t) (preferred[c] - plan[c]), left / stride[c]);
        plan[c] += (int64_t) extra;
        left -= extra * stride[c];
    }
    slots.swap(plan);
    return true;
}

// The room a RAM tier keeps pinnable above it under a pinning cap (Windows).  `cap`: the bytes pinned under the cap
// plus what more pinned when it was measured (before that: what the tier holds so far).  512 MB by default - the
// driver's own buffers for a pageable copy (#105); on NVIDIA more held experts back that the disk then served (#129).
// A discrete AMD card under Windows (HIP) failed its start with the tier 512 MB under the cap ("the warmed expert
// tables did not upload (unspecified launch failure)") and started with it a few GB under, lower for a model with
// larger experts (#924): there the room is a tenth of the cap, so it follows the cap measured with this model's own
// buffers in place.  `room_mb` >= 0 (MAYA_GLM_PIN_ROOM_MB) sets it.  Rounded up to whole 256 MB (pin_room's probes).
inline int64_t pin_cap_room(bool discrete_amd_windows, int64_t cap, int64_t room_mb) {
    static constexpr int64_t kStep = int64_t{256} << 20, kRoom = int64_t{512} << 20;
    const auto up = [](int64_t b) { return (b + kStep - 1) & ~(kStep - 1); };
    if (room_mb >= 0) return up(std::min<int64_t>(room_mb, int64_t{1} << 30) << 20);
    if (!discrete_amd_windows) return kRoom;
    return std::max(kRoom, up(std::max<int64_t>(0, cap) / 10));
}

// Whether the pinning cap is measured before the expert pool (#924, #1035).  On Windows with a discrete Radeon (HIP),
// pinning host memory up to Windows' refusal while the card's VRAM is nearly full leaves the device unusable for the
// rest of the process - the next upload fails ("unspecified launch failure") even once everything is freed - while
// the same search with VRAM to spare is harmless (measured on an RX 7900 XT 20 GB with 64 GB of RAM).  So there the
// cap is measured before the pool fills the card, the RAM tier is sized under it, and nothing pinned after the pool
// goes up to a refusal.  Not on an APU (HIP does not refuse there: apu_shared_room sizes its tier), nor in a split
// (its parts load at once: a later part's search would run with another card's pool in place).  `force`
// (MAYA_GLM_PIN_MEASURE_FIRST): "0" off, "1" on for every one-GPU host (tests, with MAYA_GLM_PIN_CAP_MB).
inline bool pin_cap_before_pool(bool windows_hip, bool integrated, int n_parts, const char* force) {
    if (n_parts != 1) return false;
    if (force != nullptr && force[0] != '\0') return std::atoi(force) != 0;
    return windows_hip && !integrated;
}

// What more pins now under a cap measured earlier: what more pinned then, less what was pinned since (never below 0)
inline int64_t pin_left_since(int64_t measured_more, int64_t pinned_since) {
    return std::max<int64_t>(0, measured_more - std::max<int64_t>(0, pinned_since));
}

// Windows with an NVIDIA card: what a pinning probe may ask for, `limit` bounded by the process's WDDM system-memory
// budget left (DXGI NON_LOCAL: Budget less CurrentUsage, which counts every pinned byte - an RTX 3050 under Windows 11
// pinned 46.75 GB in 1 GB / 256 MB pieces and was refused the next 256 MB with 0.15 GB of it left).  So a probe stops
// under the cap instead of at a refusal: on an RTX 3090 under Windows 10 the first refusal left the device unusable for
// the rest of the process - the VRAM then read 0 of 0 GB and every later pin was refused (#1366).  No budget read
// (`have` false, or a budget of 0): `limit` as before.
inline int64_t pin_probe_limit(int64_t limit, bool have, uint64_t budget, uint64_t usage) {
    if (!have || budget == 0) return limit;
    const uint64_t left = budget > usage ? budget - usage : 0;
    return left < (uint64_t) std::max<int64_t>(0, limit) ? (int64_t) left : limit;
}

// ... and whether a RAM tier's plan (`need`: its bytes and the room kept above it) passes that budget: the cap is then
// measured under the budget before the tier's first pin, not by a refused pin (#1366).  No budget read: false.
inline bool pin_plan_over_budget(int64_t need, bool have, uint64_t budget, uint64_t usage) {
    return pin_probe_limit(need, have, budget, usage) < need;
}

// A RAM tier class's slots under a pinning cap: `left` more pins, `keep` stays pinnable above the tier, `planned` the
// bytes this class and the classes after it planned, `n` this class's planned slots.  Taken class by class (each one's
// bytes off `left` before the next), the classes together never pass left - keep.
inline int64_t pin_cap_share(int64_t left, int64_t keep, int64_t planned, int64_t n) {
    const double f = (double) std::max<int64_t>(0, left - keep) / (double) std::max<int64_t>(1, planned);
    return (int64_t) (f * (double) n);
}

// The shared GPU memory a Windows APU's RAM tier leaves free above it and what is pinned after it (glm_fast_path's
// apu_shared_room): an eighth of Windows' shared GPU memory limit, 1 to 4 GB, in whole 256 MB.  With the prompt
// path's buffers in place (a GLM-5.3 quant the batched prompt path now covers) a Radeon 8065S (15.84 GB limit) failed
// its start with the tier 0.96 GB under the limit - the same "warmed expert tables did not upload (unspecified launch
// failure)" as #924's discrete card - and started with it 1.71 GB under; 1 GB was enough while those buffers were not
// there.  That limit keeps 2 GB; the buffers do not grow with the limit, hence the 4 GB ceiling.
inline int64_t apu_shared_margin(int64_t limit) {
    static constexpr int64_t kStep = int64_t{256} << 20, kMin = int64_t{1} << 30, kMax = int64_t{4} << 30;
    return std::min(kMax, std::max(kMin, (std::max<int64_t>(0, limit) / 8 + kStep - 1) & ~(kStep - 1)));
}

// An expert demoted at the last boundary (fast_boundary step 3) has no table entry until its copy to the RAM tier
// lands, so a route that uses it reaches the host as a disk miss (glm_fast_path's fast_service).  drain_of: the demotion
// of RAM slot (rclass, rslot) for that expert's key - its index in the drains, -1 none.
template <class Drain>
inline int drain_of(const std::vector<Drain>& drains, int rclass, int rslot, int key) {
    for (size_t i = 0; i < drains.size(); ++i)
        if (drains[i].rclass == rclass && drains[i].rslot == rslot && drains[i].key == key) return (int) i;
    return -1;
}
// drain_reads_vram: such a miss reads the bytes from the VRAM slot the copy reads them from while that slot is still
// draining (nothing writes it before the boundary that lands the copy frees it) - the same bytes, with no wait on the
// copy stream.  A route's service that waited for that copy instead stalled a two-GPU drafting decode on Windows (#860:
// RTX PRO 5000 + RTX 4090): the copy did not run while the device spun on that very route's answer, the device gave
// the wait up after ~30 s and went on with the previous answer's sources ("invalid expert ID or non-finite score").
// False (the slot is no longer the expert's, or another layer's): the RAM slot once the copy landed, as before.
inline bool drain_reads_vram(int drain_layer, int route_layer, char vslot_state, char draining_state) {
    return drain_layer == route_layer && vslot_state == draining_state;
}

}  // namespace maya::core::glmfast
