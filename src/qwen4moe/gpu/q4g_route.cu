// Project Maya - qwen4moe
//
// q4g_route.cu - the CUDA / HIP / emulation launchers of the exact router (gpu/q4k_route.h):
//   void q4g_route(q4g_stream_t s, const q4a_route & a);              one work-group of 256 threads
//   void q4g_route_merge(q4g_stream_t s, const q4a_route_merge & a);  grid (S)
//   void q4g_route_check();                                            at context creation (rule R4)

#include "q4k_route.h"

#include "../q4_gguf.h"  // q4::error

#include <algorithm>
#include <string>

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_route_entry(const q4a_route a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_route<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_route_merge_entry(const q4a_route_merge a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_route_merge<NT>(q4_item(), lds, a);
}

void q4g_route(q4g_stream_t s, const q4a_route & a) {
    if (a.T < 1 || a.T > 8 || a.k0 < 1 || a.T * a.k0 > 64 || a.ne < a.k0 || a.ne > 256 || a.n_tabs < 1 ||
        a.n_tabs > q4a_route_tabs || a.Z < std::min(a.ne, a.T * a.k0) || a.logits == nullptr || a.sel == nullptr ||
        a.wts == nullptr || a.cols == nullptr) {
        throw q4::error("q4g_route: 1 to 8 inputs, at most 64 slots, k0 <= ne <= 256, 1 to " +
                        std::to_string(q4a_route_tabs) + " tables of at least min(ne, T k0) experts");
    }
    for (int i = 0; i < a.n_tabs; ++i) {
        if (a.tabs[i].gm == nullptr || a.tabs[i].gn == nullptr || a.tabs[i].cols == nullptr) {
            throw q4::error("q4g_route: table " + std::to_string(i) + " has no entries, counts or slot lists");
        }
    }
    auto * k = &q4k_route_entry<q4k_route_nt>;
    Q4_LAUNCH(k, dim3(1u), dim3((unsigned) q4k_route_nt), q4k_route_lds_bytes(a.ne), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_route_merge(q4g_stream_t s, const q4a_route_merge & a) {
    if (a.S <= 0) {
        return;
    }
    auto * k = &q4k_route_merge_entry<q4k_route_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.S), dim3((unsigned) q4k_route_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_route_check() {
    q4g_check_kernel(&q4k_route_entry<q4k_route_nt>, q4k_route_nt, "q4k_route<256>");
    q4g_check_kernel(&q4k_route_merge_entry<q4k_route_nt>, q4k_route_nt, "q4k_route_merge<256>");
}
