// include/maya/core/win_pin_plan.hpp - Windows with an NVIDIA card: how much RAM a load pins for the GPU under the
// process's pinning budget (DXGI NON_LOCAL: Budget less CurrentUsage), and the steps down after a refused pin.
// Used by the GLM engine's automatic RAM tier (#1366) and maya-ik2's experts outside the VRAM tier (#1378), both only
// inside their Windows + NVIDIA blocks; tests/win_pin_plan_test.cpp checks it with a pretended budget and a pretended
// refusing allocation (no GPU).
//
// Why a margin: the budget left is an estimate, not the point of refusal.  Measured on users' PCs, a pin was refused
// 0.1 to 0.6 GiB under it (RTX 3090 under Windows 10: an automatic GLM tier of 41.50 GB against 41.68 GB left did not
// allocate where 41.00 GB set by hand did; maya-ik2 refused at 61.9 of 62.0 GiB left and at 74.9 of 75.5 GiB left).
// And after a refusal the card of that PC took no allocation of any size for the rest of the process, so the refusal
// itself has to be avoided: the plan keeps max(1.5 GiB, 3% of what is left) under the budget.
#pragma once

#include <algorithm>
#include <cstdint>

namespace maya::core::winpin {

constexpr uint64_t kStep = uint64_t{256} << 20;          // (whole 256 MiB: what the pinning probes and rounds by)
constexpr uint64_t kMinMargin = uint64_t{1536} << 20;    // (1.5 GiB)

// The part of the budget left that is never planned: max(1.5 GiB, 3% of it), rounded up to whole 256 MiB
inline uint64_t margin(uint64_t left) {
    const uint64_t m = std::max(kMinMargin, left / 100 * 3);
    return (m + kStep - 1) / kStep * kStep;
}

// What a load may plan to pin: the budget left less the margin, in whole 256 MiB (0 when the margin takes it all)
inline uint64_t cap_left(uint64_t left) {
    const uint64_t m = margin(left);
    return left > m ? (left - m) / kStep * kStep : 0;
}
inline uint64_t cap(uint64_t budget, uint64_t usage) { return cap_left(budget > usage ? budget - usage : 0); }

// maya-ik2: the experts' share of it - `room` (IK2_PIN_ROOM_MB) stays for what the load pins after them
inline uint64_t experts_cap(uint64_t left, uint64_t room) {
    const uint64_t c = cap_left(left);
    return c > room ? c - room : 0;
}

// maya-ik2, after the experts' pinning: what of the last pinned ranges is let go again.  Held to the budget and no pin
// refused: nothing (that room was never pinned).  A refusal - with or without the budget - the room, so what the load
// pins after the experts still can be
inline uint64_t room_to_free(bool by_budget, bool refused, uint64_t room) { return by_budget && !refused ? 0 : room; }

// The next size tried after a refused pin of `n` slots of `stride` bytes: 1/32 less for the first four tries, 1/8 less
// after, and never less than 512 MiB of slots a step; down to `least` (that size itself is tried once).  Below
// `least`: nothing smaller is tried (the caller stops)
inline int64_t step_less(int64_t n, int64_t least, int64_t stride, int tries) {
    const int64_t min_step = std::max<int64_t>(1, (int64_t) ((uint64_t{512} << 20) / (uint64_t) std::max<int64_t>(1, stride)));
    const int64_t less = n - std::max(min_step, tries < 4 ? n / 32 : n / 8);
    return (n > least && less < least) ? least : less;
}

enum class PinEnd { Pinned, Dead, Floor };
struct PinStep {
    PinEnd end = PinEnd::Floor;
    int64_t n = 0;           // (Pinned: the slots pinned; Dead: the size refused last)
    int tries = 0;           // (the pins tried)
    int64_t refused = -1;    // (the first size refused; -1: none)
};

// A tier of `n` slots pinned with steps down: try_pin(m) pins m slots (true) or is refused (false, nothing held).
// After a refusal alive() says whether the card still takes an allocation; where it does not, no smaller size is tried
// (each would be refused as well) and the caller says so in one line, with the setting that keeps the tier under it
template <class TryPin, class Alive>
PinStep pin_step_down(int64_t n, int64_t least, int64_t stride, TryPin&& try_pin, Alive&& alive) {
    PinStep r;
    least = std::max<int64_t>(1, least);
    for (int tries = 0; n >= least; ++tries) {
        ++r.tries;
        if (try_pin(n)) {
            r.end = PinEnd::Pinned;
            r.n = n;
            return r;
        }
        if (r.refused < 0) r.refused = n;
        if (!alive()) {
            r.end = PinEnd::Dead;
            r.n = n;
            return r;
        }
        n = step_less(n, least, stride, tries);
    }
    r.end = PinEnd::Floor;
    return r;
}

// The figure the one-line stop names after a refusal that left the card unusable: 2 GiB under what was asked, whole
// GiB, at least 1
inline int suggest_gb(double asked_gib) { return std::max(1, (int) (asked_gib - 2.0)); }

}  // namespace maya::core::winpin
