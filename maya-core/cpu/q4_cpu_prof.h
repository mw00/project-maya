// Project Maya - Maya-Core
//
// Wall-clock time per family of operations of one forward pass, for the CPU lane's measurements (docs/maya-core/CPU_LANE.md
// section 12). Off unless MAYA_Q4_CPU_PROF is set; when it is, every probe adds the time spent between its entry and its
// exit on the calling thread, which is the wall time of that family: the calling thread runs chunks of the family's work
// itself and waits for the pool inside the family's calls, so nothing is double counted and no worker thread has to be
// instrumented.
//
// The probes are placed in q4_ref.cpp only (a scope around a layer's calls), never inside a kernel: the point of the
// measurement is the split between the families, and the kernels' cost is that of the family that calls them.
//
// A report line is printed (stderr) at the end of every forward pass and the counters are cleared, so the last line of a
// run is one token (decode) or one micro-batch (prompt). Nothing allocates, and the off path is one branch per probe.

#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace q4 {
namespace cpu {
namespace prof {

enum family {
    f_ple = 0,      // PLE layer (the token n-gram embedding and its convolution)
    f_hc_mix,       // hyper-connection mix (attention half and FFN half)
    f_attn,         // the full-attention blocks (QSA)
    f_gdn,          // the recurrent (GDN) blocks
    f_hc_combine,   // hyper-connection combine
    f_moe,          // the FFN: routed experts, shared expert, router
    f_head,         // the output head
    f_count
};

inline const char * family_name(int f) {
    switch (f) {
        case f_ple:        return "ple";
        case f_hc_mix:     return "hc_mix";
        case f_attn:       return "attn";
        case f_gdn:        return "gdn";
        case f_hc_combine: return "hc_combine";
        case f_moe:        return "moe";
        case f_head:       return "head";
        default:           return "?";
    }
}

struct counters {
    double   seconds = 0.0;
    uint64_t calls   = 0;
};

inline counters * table() {
    static counters t[f_count];
    return t;
}

inline bool on() {
    static const bool v = std::getenv("MAYA_Q4_CPU_PROF") != nullptr;
    return v;
}

inline double now() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Scoped probe: adds the call's wall time to its family when MAYA_Q4_CPU_PROF is set.
struct scope {
    int     f;
    double  t0;
    explicit scope(int family_) : f(family_), t0(on() ? now() : 0.0) {}
    ~scope() {
        if (!on()) {
            return;
        }
        counters & c = table()[f];
        c.seconds += now() - t0;
        ++c.calls;
    }
};

// Prints one line for the pass that just ended and clears the counters. `label` says what the pass was ("decode",
// "prompt T"), `tokens` is what it covered, `wall` is the pass's own wall time (stamped by the caller at the top of
// the pass: the sum of the families is printed beside it, never as it, because the rows, the norms and the layer loop
// are real work outside every probe).
inline void report(const char * label, int64_t tokens, double wall) {
    if (!on()) {
        return;
    }
    counters * t     = table();
    double     total = 0.0;
    for (int i = 0; i < f_count; ++i) {
        total += t[i].seconds;
    }
    std::fprintf(stderr, "cpu-prof %s %lld token(s) %.3f ms wall", label, (long long) tokens, wall * 1e3);
    for (int i = 0; i < f_count; ++i) {
        if (t[i].calls == 0) {
            continue;
        }
        std::fprintf(stderr, " | %s %.3f ms", family_name(i), t[i].seconds * 1e3);
    }
    std::fprintf(stderr, " | sum_of_families %.3f ms\n", total * 1e3);
    for (int i = 0; i < f_count; ++i) {
        t[i] = counters();
    }
}

}  // namespace prof
}  // namespace cpu
}  // namespace q4
