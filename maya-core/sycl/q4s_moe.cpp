// Project Maya - Maya-Core
//
// q4s_moe.cpp - the SYCL launchers of the MoE kernels (gpu/q4k_moe.h, docs/maya-core/GPU_DESIGN.md 4.7, row G7 of
// section 8): the same bodies as gpu/q4g_moe.cu, under icpx -fsycl.
//
//   void q4s_router(sycl::queue & q, const q4a_router & a);        grid (T), the router of every token
//   void q4s_moe_up(sycl::queue & q, const q4a_moe & a);           grid (ceil(n_ff / 16), k_il, T)
//   void q4s_moe_down(sycl::queue & q, const q4a_moe & a);         grid (ceil(n_embd / 16), T)
//   void q4s_moe_count(sycl::queue & q, const q4a_moe & a);        grid (T), the dispatch's counts
//   void q4s_moe_scan(sycl::queue & q, const q4a_moe & a);         grid (1), the prefix sums and tiles
//   void q4s_moe_fill(sycl::queue & q, const q4a_moe & a);         grid (T), the slot lists
//   void q4s_moe_up_slots(sycl::queue & q, const q4a_moe & a);     grid (ceil(n_ff / 16), T * k_il)
//   void q4s_moe_down_slots(sycl::queue & q, const q4a_moe & a);   grid (ceil(n_embd / 16), T * k_il), into lane
//   void q4s_moe_combine(sycl::queue & q, const q4a_moe & a);      grid (ceil(n_embd / 16), T), combine only
//   void q4s_moe_check(sycl::queue & q);                           at context creation (rule R4): every instance
//   void q4s_moe_check_sample(sycl::queue & q);                    one instance of each family (a kernel test on a
//                                                                  JIT device: a bundle build per instance there)
//
// The kernels are submitted to q (asynchronous); a type without a decoder or a bad shape throws q4::error before
// anything is submitted. Every kernel carries Q4S_KERNEL(NT) (sub-group Q4_SYCL_SG, work-group NT, no optional
// aspect), and q4s_moe_check(q) checks every instance on the device at context creation (rule R4).

#include "../gpu/q4k_moe.h"

#include <string>

// the kernels' names: q4s_moe_check looks them up
template <int NT> class q4s_k_router;
template <int NT, uint32_t TYPE> class q4s_k_moe_up;
template <int NT, uint32_t TYPE> class q4s_k_moe_down;
template <int NT, uint32_t TYPE> class q4s_k_moe_up_slots;
template <int NT, uint32_t TYPE> class q4s_k_moe_down_slots;
template <int NT, uint32_t TYPE> class q4s_k_moe_down_slots_direct;
template <int NT> class q4s_k_moe_count;
template <int NT> class q4s_k_moe_scan;
template <int NT> class q4s_k_moe_fill;
template <int NT> class q4s_k_moe_combine;

namespace {

// the work-group sizes of the launches (rule R4: a launcher submits exactly its kernel's NT; multiple of 64)
constexpr int q4s_moe_nt       = 256;
constexpr int q4s_moe_small_nt = 64;

template <int NT> void q4s_router_t(sycl::queue & q, const q4a_router & a) {
    const size_t lds_bytes = q4a_router_lds(NT, a.ne, a.k0, a.n_groups);
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(lds_bytes), h);
        h.parallel_for<q4s_k_router<NT>>(q4s_range((size_t) a.T, 1, 1, (size_t) NT),
                                         [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                             q4k_router<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                         });
    });
}

template <int NT, uint32_t TYPE> void q4s_moe_up_t(sycl::queue & q, const q4a_moe & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_moe_up<NT, TYPE>>(
            q4s_range((size_t) ((a.n_ff + 15) / 16), (size_t) a.k_il, (size_t) a.T, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_moe_up<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int NT, uint32_t TYPE> void q4s_moe_down_t(sycl::queue & q, const q4a_moe & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_moe_down<NT, TYPE>>(
            q4s_range((size_t) ((a.n_embd + 15) / 16), (size_t) a.T, 1, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_moe_down<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int NT, uint32_t TYPE> void q4s_moe_up_slots_t(sycl::queue & q, const q4a_moe & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_moe_up_slots<NT, TYPE>>(
            q4s_range((size_t) ((a.n_ff + 15) / 16), (size_t) ((int64_t) a.T * (int64_t) a.k_il), 1, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_moe_up_slots<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int NT, uint32_t TYPE> void q4s_moe_down_slots_t(sycl::queue & q, const q4a_moe & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_moe_down_slots<NT, TYPE>>(
            q4s_range((size_t) ((a.n_embd + 15) / 16), (size_t) ((int64_t) a.T * (int64_t) a.k_il), 1, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_moe_down_slots<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int NT, uint32_t TYPE> void q4s_moe_down_slots_direct_t(sycl::queue & q, const q4a_moe & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_moe_down_slots_direct<NT, TYPE>>(
            q4s_range((size_t) ((a.n_embd + 15) / 16), (size_t) a.k_il, (size_t) a.T, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_moe_down_slots_direct<NT, TYPE>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

template <int NT> void q4s_moe_count_t(sycl::queue & q, const q4a_moe & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_moe_count<NT>>(q4s_range((size_t) a.T, 1, 1, (size_t) NT),
                                           [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                               q4k_moe_count<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                           });
    });
}

template <int NT> void q4s_moe_scan_t(sycl::queue & q, const q4a_moe & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(q4k_moe_scan_lds(NT)), h);
        h.parallel_for<q4s_k_moe_scan<NT>>(q4s_range(1, 1, 1, (size_t) NT),
                                          [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                              q4k_moe_scan<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                          });
    });
}

template <int NT> void q4s_moe_fill_t(sycl::queue & q, const q4a_moe & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_moe_fill<NT>>(q4s_range((size_t) a.T, 1, 1, (size_t) NT),
                                          [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                                              q4k_moe_fill<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
                                          });
    });
}

template <int NT> void q4s_moe_combine_t(sycl::queue & q, const q4a_moe & a) {
    q.submit([&](sycl::handler & h) {
        q4s_lds_acc lds(q4s_lds_size(0), h);
        h.parallel_for<q4s_k_moe_combine<NT>>(
            q4s_range((size_t) ((a.n_embd + 15) / 16), (size_t) a.T, 1, (size_t) NT),
            [=](sycl::nd_item<3> ndi) Q4S_KERNEL(NT) {
                q4k_moe_combine<NT>(q4_item(ndi), q4s_lds_ptr(lds), a);
            });
    });
}

}  // namespace

void q4s_router(sycl::queue & q, const q4a_router & a) {
    q4a_check_router(a);
    q4s_router_t<q4s_moe_nt>(q, a);
}

void q4s_moe_up(sycl::queue & q, const q4a_moe & a) {
    q4a_check_moe(a);
    if (a.k_il == 0) {
        return;
    }
    switch (q4a_moe_gu_type(a)) {
#define Q4_CASE(T) case q4::T_##T: q4s_moe_up_t<q4s_moe_nt, q4::T_##T>(q, a); break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_moe_up: no decoder for type " + std::to_string(q4a_moe_gu_type(a)));
    }
}

void q4s_moe_down(sycl::queue & q, const q4a_moe & a) {
    q4a_check_moe(a);
    if (a.k_il == 0) {
        return;
    }
    switch (a.down.type) {
#define Q4_CASE(T) case q4::T_##T: q4s_moe_down_t<q4s_moe_nt, q4::T_##T>(q, a); break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_moe_down: no decoder for type " + std::to_string(a.down.type));
    }
}

void q4s_moe_count(sycl::queue & q, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.zero_counts) {
        q.memset(a.counts, 0, (size_t) a.n_expert * sizeof(int32_t));  // in-order queues: after the earlier work
    }
    q4s_moe_count_t<q4s_moe_small_nt>(q, a);
}

void q4s_moe_scan(sycl::queue & q, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    q4s_moe_scan_t<q4s_moe_nt>(q, a);
}

void q4s_moe_fill(sycl::queue & q, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    q4s_moe_fill_t<q4s_moe_small_nt>(q, a);
}

void q4s_moe_up_slots(sycl::queue & q, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.k_il == 0) {
        return;
    }
    switch (q4a_moe_gu_type(a)) {
#define Q4_CASE(T) case q4::T_##T: q4s_moe_up_slots_t<q4s_moe_nt, q4::T_##T>(q, a); break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_moe_up_slots: no decoder for type " + std::to_string(q4a_moe_gu_type(a)));
    }
}

void q4s_moe_down_slots(sycl::queue & q, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.k_il == 0) {
        return;
    }
    switch (a.down.type) {
#define Q4_CASE(T) case q4::T_##T: q4s_moe_down_slots_t<q4s_moe_nt, q4::T_##T>(q, a); break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_moe_down_slots: no decoder for type " + std::to_string(a.down.type));
    }
}

void q4s_moe_down_slots_direct(sycl::queue & q, const q4a_moe & a) {
    q4a_check_moe_down_slots_direct(a);
    if (a.k_il == 0) {
        return;
    }
    switch (a.down.type) {
#define Q4_CASE(T) case q4::T_##T: q4s_moe_down_slots_direct_t<q4s_moe_nt, q4::T_##T>(q, a); break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4s_moe_down_slots_direct: no decoder for type " + std::to_string(a.down.type));
    }
}

void q4s_moe_combine(sycl::queue & q, const q4a_moe & a) {
    if (a.act == nullptr) {
        const uint64_t slots = (a.T > 0 && a.k0 > 0) ? ((uint64_t) a.T * (uint64_t) a.k0) : 0u;
        if (a.T <= 0 || a.T > 65535 || a.n_embd <= 0 || a.n_expert <= 0 || a.k0 <= 0 || a.k0 > a.n_expert ||
            a.k_il < 1 || a.k_il > a.k0 || a.wts == nullptr || a.lane == nullptr || a.sh == nullptr ||
            a.out == nullptr || a.ldlane < a.n_embd || a.ldh < a.n_embd || a.ldo < a.n_embd || a.lwt < a.k0 ||
            slots == 0u || (uint64_t) a.ldlane > (UINT64_MAX / sizeof(float)) / slots) {
            throw q4::error("moe_combine: invalid deferred combine arguments");
        }
    } else {
        q4a_check_moe(a);
    }
    if (a.k_il == 0) {
        return;
    }
    q4s_moe_combine_t<q4s_moe_nt>(q, a);
}

// One instance of each family, the four expert kernels at one weight type: a kernel test calls this where the full
// check would build 105 bundles (DPC++ compiles the module for a JIT device on each get_kernel_bundle, which is
// minutes on the OpenCL CPU device). The backend's context creation calls q4s_moe_check itself.
void q4s_moe_check_sample(sycl::queue & q) {
    q4s_check_kernel<q4s_k_router<q4s_moe_nt>>(q, (size_t) q4s_moe_nt, "q4k_router<256>");
    q4s_check_kernel<q4s_k_moe_count<q4s_moe_small_nt>>(q, (size_t) q4s_moe_small_nt, "q4k_moe_count<64>");
    q4s_check_kernel<q4s_k_moe_scan<q4s_moe_nt>>(q, (size_t) q4s_moe_nt, "q4k_moe_scan<256>");
    q4s_check_kernel<q4s_k_moe_fill<q4s_moe_small_nt>>(q, (size_t) q4s_moe_small_nt, "q4k_moe_fill<64>");
    q4s_check_kernel<q4s_k_moe_combine<q4s_moe_nt>>(q, (size_t) q4s_moe_nt, "q4k_moe_combine<256>");
    q4s_check_kernel<q4s_k_moe_up<q4s_moe_nt, q4::T_Q4_K>>(q, (size_t) q4s_moe_nt, "q4k_moe_up<256, Q4_K>");
    q4s_check_kernel<q4s_k_moe_down<q4s_moe_nt, q4::T_Q4_K>>(q, (size_t) q4s_moe_nt, "q4k_moe_down<256, Q4_K>");
    q4s_check_kernel<q4s_k_moe_up_slots<q4s_moe_nt, q4::T_Q4_K>>(q, (size_t) q4s_moe_nt,
                                                                 "q4k_moe_up_slots<256, Q4_K>");
    q4s_check_kernel<q4s_k_moe_down_slots<q4s_moe_nt, q4::T_Q4_K>>(q, (size_t) q4s_moe_nt,
                                                                   "q4k_moe_down_slots<256, Q4_K>");
    q4s_check_kernel<q4s_k_moe_down_slots_direct<q4s_moe_nt, q4::T_Q4_K>>(q, (size_t) q4s_moe_nt,
                                                                          "q4k_moe_down_slots_direct<256, Q4_K>");
}

void q4s_moe_check(sycl::queue & q) {
    q4s_check_kernel<q4s_k_router<q4s_moe_nt>>(q, (size_t) q4s_moe_nt, "q4k_router<256>");
    q4s_check_kernel<q4s_k_moe_count<q4s_moe_small_nt>>(q, (size_t) q4s_moe_small_nt, "q4k_moe_count<64>");
    q4s_check_kernel<q4s_k_moe_scan<q4s_moe_nt>>(q, (size_t) q4s_moe_nt, "q4k_moe_scan<256>");
    q4s_check_kernel<q4s_k_moe_fill<q4s_moe_small_nt>>(q, (size_t) q4s_moe_small_nt, "q4k_moe_fill<64>");
    q4s_check_kernel<q4s_k_moe_combine<q4s_moe_nt>>(q, (size_t) q4s_moe_nt, "q4k_moe_combine<256>");
#define Q4_CASE_T(T)                                                                                            \
    q4s_check_kernel<q4s_k_moe_up<q4s_moe_nt, q4::T_##T>>(q, (size_t) q4s_moe_nt, "q4k_moe_up<256, " #T ">");    \
    q4s_check_kernel<q4s_k_moe_down<q4s_moe_nt, q4::T_##T>>(q, (size_t) q4s_moe_nt, "q4k_moe_down<256, " #T ">");\
    q4s_check_kernel<q4s_k_moe_up_slots<q4s_moe_nt, q4::T_##T>>(q, (size_t) q4s_moe_nt,                        \
                                                                "q4k_moe_up_slots<256, " #T ">");             \
    q4s_check_kernel<q4s_k_moe_down_slots<q4s_moe_nt, q4::T_##T>>(q, (size_t) q4s_moe_nt,                      \
                                                                  "q4k_moe_down_slots<256, " #T ">");          \
    q4s_check_kernel<q4s_k_moe_down_slots_direct<q4s_moe_nt, q4::T_##T>>(                                       \
        q, (size_t) q4s_moe_nt, "q4k_moe_down_slots_direct<256, " #T ">");
    Q4_WTYPES(Q4_CASE_T)
#undef Q4_CASE_T
}
