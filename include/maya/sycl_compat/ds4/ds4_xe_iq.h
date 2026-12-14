// maya-ds4 on Intel Xe2 (Arc Pro B70): the routed experts' token kernels (ds4_iq.cu gate_up_kernel / down_kernel,
// Maya-XS's IQ1_S experts).
#pragma once
#include <sycl/sycl.hpp>

#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <array>
#include <vector>

#define MAYA_DS4_XE_IQ 1

namespace maya::sycl_compat::ds4 {

// DS4_XE_IQ=0: a plain step's IQ1_S gate/up and down (one entry an expert) on the engine's gate_up_kernel /
// down_kernel as before; default on: ds4_iq.cu's xe_gu1_kernel / xe_dn1_kernel, the same sums in the same order.
// xe_iq_force (a bench's): -1 the environment, 0 off, 1 on.
inline int& xe_iq_force() {
    static int f = -1;
    return f;
}
inline bool xe_iq_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XE_IQ");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return xe_iq_force() >= 0 ? xe_iq_force() != 0 : on;
}

// DS4_XE_WIN_IQ=0: a verify window's IQ1_S gate/up and down (the grouped entries, 1 to 6 a group) on the engine's
// gate_up_kernel / down_kernel as before; default 1: ds4_iq.cu's xe_guw_kernel / xe_dnw_kernel, the same sums in the
// same order without the entry lists in local memory and their barriers; 2: as 1 with the gate/up's grid read from
// global memory (no local copy).  The down reads the grid from global memory in both.
inline int xe_win_iq() {
    static const int v = [] {
        const char* e = std::getenv("DS4_XE_WIN_IQ");
        return e == nullptr ? 1 : std::atoi(e);
    }();
    return v;
}

// DS4_XE_IQ_TRACE=1 (a developer's tool): every iq::gate_up / iq::down call counted by its shape, a line each on
// stderr at the end ("xeiq\t<count>\t<role> tg tu td n_embd n_ff groups ne_max grp act")
inline bool xe_iq_trace_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XE_IQ_TRACE");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}
struct XeIqTrace {
    std::mutex m;
    std::map<std::string, unsigned long long> n;
    ~XeIqTrace() {
        for (const auto& [k, c] : n) std::fprintf(stderr, "xeiq\t%llu\t%s\n", c, k.c_str());
    }
};
inline XeIqTrace& xe_iq_trace_rows() {
    static XeIqTrace t;
    return t;
}
template <class Args>
inline void xe_iq_trace(const char* role, const Args& a, int groups, int ne_max) {
    std::string k = std::string(role) + " tg " + std::to_string(a.tg) + " tu " + std::to_string(a.tu) + " td " +
                    std::to_string(a.td) + " n_embd " + std::to_string(a.n_embd) + " n_ff " + std::to_string(a.n_ff) +
                    " groups " + std::to_string(groups) + " ne_max " + std::to_string(ne_max) + " grp " +
                    std::to_string(a.grp_ptr != nullptr) + " act " + std::to_string(a.act) + " tr " +
                    std::to_string(a.tr[0]) + "," + std::to_string(a.tr[1]) + "," + std::to_string(a.tr[2]);
    XeIqTrace& t = xe_iq_trace_rows();
    std::lock_guard<std::mutex> lk(t.m);
    ++t.n[k];
}

}  // namespace maya::sycl_compat::ds4
