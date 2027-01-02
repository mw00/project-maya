// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4g_gemvf.cu - the CUDA / HIP / emulation entry points and launchers of the fast GEMV family (gpu/q4k_gemvf.h). The
// SYCL twin is sycl/q4s_gemvf.cpp.
//
//   void q4g_gemv_fast(q4g_stream_t s, const q4a_mm & a, int prec, int force_g = 0, int force_nck = 0)
//        the types of Q4_WFTYPES (x = the rows of q4g_quant_fast at precision prec) and Q4_WFFLOATS (FP32 x);
//        T = 1 to 8; force_g / force_nck pin the plan (tests)
//   void q4g_quant_fast(q4g_stream_t s, const q4a_mm & a, int prec)   the activation rows of x (T up to 65535)
//   bool q4g_gemv_fast_supported(uint32_t type)
//   void q4g_gemv_fast_check()   at context creation (rule R4): every instance runs NT threads on this device
//
// A bad launch (q4f_check) throws q4::error before anything is queued. Grid: the plan's (one tile of 16 / G rows per
// work-group), NT = 256, the plan's group-local memory (at most 16 KB of staging plus the partial sums).

#include "q4k_gemvf.h"

#include <string>

template <int NT, uint32_t TYPE, int TC, int P>
__global__ void Q4_CUDA_LB(NT, TC <= 2 ? 2 : 1) q4k_gemvf_entry(const q4a_gemvf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_gemvf<NT, TYPE, TC, P>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE, int P, bool DOWN>
__global__ void Q4_CUDA_LB(NT, 2) q4k_moevf_entry(const q4a_moevf a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moevf_body<NT, TYPE, P, DOWN>(q4_item(), lds, a);
}

template <int NT, int P> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_quantf_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_quantf<NT, P>(q4_item(), lds, a);
}

#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
template <int NT, uint32_t TYPE, int P, int TC, int G>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvf_direct_entry(const q4a_mm a) {
    q4k_gemvf_direct<NT, TYPE, P, TC, G>(q4_item(), a);
}

template <int NT, int P, int TC = 1>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvf_direct_q8_r2_entry(const q4a_mm a) {
    q4k_gemvf_direct_q8_r2<NT, P, TC>(q4_item(), a);
}

template <int NT, int P, int G>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvf_direct_q6k_r4_entry(const q4a_mm a) {
    q4k_gemvf_direct_q6k_r4<NT, P, G>(q4_item(), a, 0);
}

template <int NT, int P, int TC, int G>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvf_direct_q6k_r2_entry(const q4a_mm a) {
    q4k_gemvf_direct_q6k_r2<NT, P, TC, G>(q4_item(), a, 0);
}

template <int NT, int P, int TC, int G>
__global__ void Q4_CUDA_LB(NT, 4) q4k_gemvf_direct_q6k_r2_lds_entry(const q4a_mm a) {
    q4k_gemvf_direct_q6k_r2_lds<NT, P, TC, G>(q4_item(), a, 0);
}

namespace {
struct q4g_gemvf_caps_t {
    int n_cu      = 0;
    int warp_size = 32;
};

q4g_gemvf_caps_t q4g_gemvf_dev_caps() {
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        return {};
    }
    static q4g_gemvf_caps_t cache[64] = {};
    if (cache[dev].n_cu > 0) {
        return cache[dev];
    }
    q4g_device_prop_t p{};
    q4g_gemvf_caps_t  c{};
    if (Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success)) {
        c.n_cu      = p.multiProcessorCount > 0 ? p.multiProcessorCount : 40;
        c.warp_size = p.warpSize > 0 ? p.warpSize : 32;
    } else {
        (void) Q4G(GetLastError)();
        c.n_cu      = 40;
        c.warp_size = 32;
    }
    cache[dev] = c;
    return c;
}
}  // namespace

#if defined(Q4_GPU_CUDA)
template <int NT, int TC = 1>
__global__ void Q4_CUDA_LB(NT, 8) q4k_gemvf_q8_p1_w32_entry(const q4a_mm a) {
    q4k_gemvf_q8_p1_w32<NT, TC>(q4_item(), a);
}

template <int NT>
__global__ void Q4_CUDA_LB(NT, 8) q4k_gemvf_q8_p1_w32_multi_entry(
    const q4a_mm a0, const q4a_mm a1, const q4a_mm a2, const q4a_mm a3,
    int n, int b1, int b2, int b3) {
    const q4_item it = q4_item();
    const int bx = it.bx();
    if (bx < b1) {
        q4k_gemvf_q8_p1_w32<NT, 1>(it, a0, 0);
    } else if (n > 2 && bx >= b2) {
        if (n > 3 && bx >= b3) {
            q4k_gemvf_q8_p1_w32<NT, 1>(it, a3, b3);
        } else {
            q4k_gemvf_q8_p1_w32<NT, 1>(it, a2, b2);
        }
    } else {
        q4k_gemvf_q8_p1_w32<NT, 1>(it, a1, b1);
    }
}

static inline bool q4g_q8_p1_w32_ok(const q4a_mm & a, int prec) {
    return prec == 1 && a.w.type == q4::T_Q8_0 && a.w.data != nullptr && a.w.experts == nullptr &&
           a.w.n_out >= 128 && a.w.n_in >= 1024 && (a.w.n_in & 1023) == 0 &&
           (((uintptr_t) a.w.data & 15u) == 0u) && ((a.w.row_bytes & 15u) == 0u);
}
#endif

template <int NT, int P>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_gemvf_direct_q8_r2_multi_entry(
    const q4a_mm a0, const q4a_mm a1, const q4a_mm a2, const q4a_mm a3,
    int n, int b1, int b2, int b3) {
    const q4_item it = q4_item();
    const int bx = it.bx();
    if (bx < b1) {
        q4k_gemvf_direct_q8_r2<NT, P>(it, a0, 0);
    } else if (n > 2 && bx >= b2) {
        if (n > 3 && bx >= b3) {
            q4k_gemvf_direct_q8_r2<NT, P>(it, a3, b3);
        } else {
            q4k_gemvf_direct_q8_r2<NT, P>(it, a2, b2);
        }
    } else {
        q4k_gemvf_direct_q8_r2<NT, P>(it, a1, b1);
    }
}

template <int NT, int P, int LANES = 16>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moevf_down_q4_0_fast_entry(const q4a_moevf a) {
    q4k_moevf_down_q4_0_fast_body<NT, P, LANES>(q4_item(), a);
}
#endif

namespace {

template <uint32_t TYPE, int P> void q4g_gemvf_t(q4g_stream_t s, const q4a_gemvf & g, int lds, int grid) {
    void (*k)(const q4a_gemvf) = nullptr;
    switch (q4_gemv_tc(g.mm.T)) {
        case 1: k = &q4k_gemvf_entry<Q4_GEMV_NT, TYPE, 1, P>; break;
        case 2: k = &q4k_gemvf_entry<Q4_GEMV_NT, TYPE, 2, P>; break;
        case 4: k = &q4k_gemvf_entry<Q4_GEMV_NT, TYPE, 4, P>; break;
        default: k = &q4k_gemvf_entry<Q4_GEMV_NT, TYPE, 8, P>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) Q4_GEMV_NT), (size_t) lds, s, g);
}

}  // namespace

bool q4g_gemv_fast_supported(uint32_t type) {
    return q4f_has(type);
}

// the routed experts at T <= 8 (q4k_gemvf.h, q4a_moevf): one launch per pass
namespace {

using moevf_k = void (*)(const q4a_moevf);

template <uint32_t TYPE, int P, bool DOWN> void q4g_moevf_t(q4g_stream_t s, const q4a_moevf & g) {
    moevf_k k = &q4k_moevf_entry<Q4_GEMV_NT, TYPE, P, DOWN>;
    // the rows pass: one work-group per (tile, slot, token); the down pass: per (tile, token), the slots inside
    const unsigned gy = DOWN ? (unsigned) g.mm.T : (unsigned) (g.mm.T * g.k_il);
    const dim3 grid((unsigned) ((g.mm.w.n_out + 15) / 16), gy, 1u);
    Q4_LAUNCH(k, grid, dim3((unsigned) Q4_GEMV_NT), (size_t) q4f_moe_lds(g.mm.w.row_bytes), s, g);
}

template <uint32_t TYPE, int P> void q4g_moevf_pp(q4g_stream_t s, const q4a_moevf & g, bool down) {
    if (down) {
        q4g_moevf_t<TYPE, P, true>(s, g);
    } else {
        q4g_moevf_t<TYPE, P, false>(s, g);
    }
}

template <bool DOWN> void q4g_moevf_one(q4g_stream_t s, const q4a_moevf & g, int prec) {
    switch (g.mm.w.type) {
#define Q4_CASE(T)                                                                                                \
    case q4::T_##T:                                                                                               \
        prec == 2 ? q4g_moevf_pp<q4::T_##T, 2>(s, g, DOWN) : q4g_moevf_pp<q4::T_##T, 1>(s, g, DOWN);               \
        break;
        Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T)                              \
    case q4::T_##T:                             \
        q4g_moevf_pp<q4::T_##T, 1>(s, g, DOWN); \
        break;
        Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_moevf: no fast GEMV for type " + std::to_string(g.mm.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

}  // namespace

void q4g_moevf_rows(q4g_stream_t s, const q4a_moevf & a, int prec) {
    q4f_moe_check(a, prec, "moevf_rows");
    q4g_moevf_one<false>(s, a, prec);
}

void q4g_moevf_down(q4g_stream_t s, const q4a_moevf & a, int prec) {
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    if (a.mm.w.type == q4::T_Q4_0 && (a.mm.w.n_in & 31) == 0 && a.mm.w.n_out > 0 && a.mm.T > 0 && a.mm.T <= 16 &&
        a.k_il > 0 && a.k_il <= a.k0 && (prec == 1 || prec == 2)) {
        const int nb = a.mm.w.n_in >> 5;
        if (nb <= 8) {
            const dim3 grid((unsigned) ((a.mm.w.n_out + 15) / 16), (unsigned) a.mm.T, 1u);
            if (prec == 2) {
                Q4_LAUNCH((&q4k_moevf_down_q4_0_fast_entry<128, 2, 8>), grid, dim3(128u), 0u, s, a);
            } else {
                Q4_LAUNCH((&q4k_moevf_down_q4_0_fast_entry<128, 1, 8>), grid, dim3(128u), 0u, s, a);
            }
        } else {
            const dim3 grid((unsigned) ((a.mm.w.n_out + 7) / 8), (unsigned) a.mm.T, 1u);
            if (prec == 2) {
                Q4_LAUNCH((&q4k_moevf_down_q4_0_fast_entry<128, 2, 16>), grid, dim3(128u), 0u, s, a);
            } else {
                Q4_LAUNCH((&q4k_moevf_down_q4_0_fast_entry<128, 1, 16>), grid, dim3(128u), 0u, s, a);
            }
        }
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    q4f_moe_check(a, prec, "moevf_down");
    q4g_moevf_one<true>(s, a, prec);
}

bool q4g_moevf_supported(uint32_t type, uint64_t row_bytes) {
    return q4f_has(type) && 16u * row_bytes <= (uint64_t) q4f_budget;
}

void q4g_gemv_fast(q4g_stream_t s, const q4a_mm & a, int prec, int force_g, int force_nck, int scale_cu) {
    q4f_check(a, prec, "gemv_fast");
    q4f_plan p = q4f_plan_of(a, q4_gemv_tc(a.T), force_g, force_nck, 0, scale_cu);
#if defined(Q4_GPU_HIP)
    // RDNA: use the whole row in one item when halving the rows per work-group makes it fit. The default plan chunks
    // first; on gfx1151 that needlessly repeats the staging barriers of every 2048-value projection.
    if (force_g == 0 && force_nck == 0 && p.nck > 1 && p.G < 16) {
        const q4f_plan whole = q4f_plan_of(a, q4_gemv_tc(a.T), 2 * p.G, 1);
        if (whole.stage <= (int) q4f_budget) {
            p = whole;
        }
    }
#endif
    q4f_check(a, prec, "gemv_fast", &p);
    if (a.w.n_out == 0) {
        return;
    }
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    const bool direct_shape =
        (a.w.type == q4::T_Q8_0) ? ((a.w.n_in % 32) == 0 && a.w.n_in >= 512)
                                 : ((a.w.n_in % 256) == 0);
    if (force_g == 0 && force_nck == 0 && a.T >= 1 && a.T <= 8 && a.w.n_out >= 128 && direct_shape &&
        (a.w.type == q4::T_Q4_K || a.w.type == q4::T_Q5_K || a.w.type == q4::T_Q6_K || a.w.type == q4::T_Q8_0)) {
#if defined(Q4_GPU_HIP)
        const bool     use_g2 = (a.w.type == q4::T_Q6_K) ? (a.w.n_out <= 4096 && a.w.n_in >= 512)
                                                         : (a.w.n_out < 1024 && a.w.n_in >= 1024);
#else
        const bool     use_g2 = (a.w.n_out < 1024 && a.w.n_in >= 1024);
#endif
        const int tc = q4_gemv_tc(a.T);
        if (a.w.type == q4::T_Q6_K && a.w.n_out >= 512) {
            const q4g_gemvf_caps_t dc     = q4g_gemvf_dev_caps();
            const bool             g2_q6k = q4f_q6k_use_g2(a.w.n_out, a.w.n_in, scale_cu, dc.n_cu, dc.warp_size);
            if (tc == 1) {
                if (a.w.n_in <= 16384) {
                    const unsigned grid = g2_q6k ? (unsigned) ((a.w.n_out + 7) / 8) : (unsigned) ((a.w.n_out + 15) / 16);
                    void (*k4)(const q4a_mm) = g2_q6k
                        ? (prec == 2 ? &q4k_gemvf_direct_q6k_r4_entry<64, 2, 2> : &q4k_gemvf_direct_q6k_r4_entry<64, 1, 2>)
                        : (prec == 2 ? &q4k_gemvf_direct_q6k_r4_entry<64, 2, 1> : &q4k_gemvf_direct_q6k_r4_entry<64, 1, 1>);
                    Q4_LAUNCH(k4, dim3(grid), dim3(64u), 0u, s, a);
                } else {
                    const unsigned grid = g2_q6k ? (unsigned) ((a.w.n_out + 3) / 4) : (unsigned) ((a.w.n_out + 7) / 8);
                    void (*k2)(const q4a_mm) = g2_q6k
                        ? (prec == 2 ? &q4k_gemvf_direct_q6k_r2_entry<64, 2, 1, 2> : &q4k_gemvf_direct_q6k_r2_entry<64, 1, 1, 2>)
                        : (prec == 2 ? &q4k_gemvf_direct_q6k_r2_entry<64, 2, 1, 1> : &q4k_gemvf_direct_q6k_r2_entry<64, 1, 1, 1>);
                    Q4_LAUNCH(k2, dim3(grid), dim3(64u), 0u, s, a);
                }
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            } else {
                const unsigned grid = g2_q6k ? (unsigned) ((a.w.n_out + 7) / 8) : (unsigned) ((a.w.n_out + 15) / 16);
                void (*kl)(const q4a_mm) = nullptr;
                if (tc == 2) {
                    kl = g2_q6k
                        ? (prec == 2 ? &q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 2, 2> : &q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 2, 2>)
                        : (prec == 2 ? &q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 2, 1> : &q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 2, 1>);
                } else if (tc == 4) {
                    kl = g2_q6k
                        ? (prec == 2 ? &q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 4, 2> : &q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 4, 2>)
                        : (prec == 2 ? &q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 4, 1> : &q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 4, 1>);
                } else {
                    kl = g2_q6k
                        ? (prec == 2 ? &q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 8, 2> : &q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 8, 2>)
                        : (prec == 2 ? &q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 8, 1> : &q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 8, 1>);
                }
                Q4_LAUNCH(kl, dim3(grid), dim3(128u), 0u, s, a);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
        }
#if defined(Q4_GPU_CUDA)
        if (q4g_q8_p1_w32_ok(a, prec)) {
            const unsigned grid = (unsigned) ((a.w.n_out + 3) / 4);
            void (*kw)(const q4a_mm) = nullptr;
            if (tc == 1) kw = &q4k_gemvf_q8_p1_w32_entry<128, 1>;
            else if (tc == 2) kw = &q4k_gemvf_q8_p1_w32_entry<128, 2>;
            else if (tc == 4) kw = &q4k_gemvf_q8_p1_w32_entry<128, 4>;
            else kw = &q4k_gemvf_q8_p1_w32_entry<128, 8>;
            Q4_LAUNCH(kw, dim3(grid), dim3(128u), 0u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        if (a.w.type == q4::T_Q8_0 && !use_g2) {
            const unsigned grid = (unsigned) ((a.w.n_out + 7) / 8);
            void (*kr2)(const q4a_mm) = nullptr;
            if (tc == 1) {
                kr2 = prec == 2 ? &q4k_gemvf_direct_q8_r2_entry<64, 2, 1> : &q4k_gemvf_direct_q8_r2_entry<64, 1, 1>;
            } else if (tc == 2) {
                kr2 = prec == 2 ? &q4k_gemvf_direct_q8_r2_entry<64, 2, 2> : &q4k_gemvf_direct_q8_r2_entry<64, 1, 2>;
            } else if (tc == 4) {
                kr2 = prec == 2 ? &q4k_gemvf_direct_q8_r2_entry<64, 2, 4> : &q4k_gemvf_direct_q8_r2_entry<64, 1, 4>;
            } else {
                kr2 = prec == 2 ? &q4k_gemvf_direct_q8_r2_entry<64, 2, 8> : &q4k_gemvf_direct_q8_r2_entry<64, 1, 8>;
            }
            Q4_LAUNCH(kr2, dim3(grid), dim3(64u), 0u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        const unsigned grid   = use_g2 ? (unsigned) ((a.w.n_out + 1) / 2) : (unsigned) ((a.w.n_out + 3) / 4);
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DIRECT_PICK_G(T, G)                                                                              \
    if (tc == 1) {                                                                                          \
        k = prec == 2 ? &q4k_gemvf_direct_entry<64, q4::T_##T, 2, 1, G>                                     \
                      : &q4k_gemvf_direct_entry<64, q4::T_##T, 1, 1, G>;                                    \
    } else if (tc == 2) {                                                                                   \
        k = prec == 2 ? &q4k_gemvf_direct_entry<64, q4::T_##T, 2, 2, G>                                     \
                      : &q4k_gemvf_direct_entry<64, q4::T_##T, 1, 2, G>;                                    \
    } else if (tc == 4) {                                                                                   \
        k = prec == 2 ? &q4k_gemvf_direct_entry<64, q4::T_##T, 2, 4, G>                                     \
                      : &q4k_gemvf_direct_entry<64, q4::T_##T, 1, 4, G>;                                    \
    } else {                                                                                                \
        k = prec == 2 ? &q4k_gemvf_direct_entry<64, q4::T_##T, 2, 8, G>                                     \
                      : &q4k_gemvf_direct_entry<64, q4::T_##T, 1, 8, G>;                                    \
    }
#define Q4_DIRECT_PICK(T)                                                                                   \
    case q4::T_##T:                                                                                         \
        if (use_g2) { Q4_DIRECT_PICK_G(T, 2) } else { Q4_DIRECT_PICK_G(T, 1) }                              \
        break;
        switch (a.w.type) {
            Q4_DIRECT_PICK(Q4_K)
            Q4_DIRECT_PICK(Q5_K)
            Q4_DIRECT_PICK(Q6_K)
            Q4_DIRECT_PICK(Q8_0)
            default: break;
        }
#undef Q4_DIRECT_PICK
#undef Q4_DIRECT_PICK_G
        Q4_LAUNCH(k, dim3(grid), dim3(64u), 0u, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    q4a_gemvf g;
    g.mm    = a;
    g.G     = p.G;
    g.nck   = p.nck;
    g.stage = p.stage;
    g.tpw   = p.tpw;
    switch (a.w.type) {
#define Q4_CASE(T)                                                                                         \
    case q4::T_##T:                                                                                        \
        prec == 2 ? q4g_gemvf_t<q4::T_##T, 2>(s, g, p.lds, p.grid) : q4g_gemvf_t<q4::T_##T, 1>(s, g, p.lds, p.grid);      \
        break;
        Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T)                                 \
    case q4::T_##T:                                \
        q4g_gemvf_t<q4::T_##T, 1>(s, g, p.lds, p.grid);    \
        break;
        Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_gemv_fast: no fast GEMV for type " + std::to_string(a.w.type));
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_quant_fast(q4g_stream_t s, const q4a_mm & a, int prec) {
    q4f_check(a, prec, "quant_fast");
    const int  nb   = a.w.n_in / 32;
    const int  rows = Q4_GEMV_NT / 16;
    const dim3 grid((unsigned) ((nb + rows - 1) / rows), (unsigned) a.T, 1u);
    void (*k)(const q4a_mm) = prec == 2 ? &q4k_quantf_entry<Q4_GEMV_NT, 2> : &q4k_quantf_entry<Q4_GEMV_NT, 1>;
    Q4_LAUNCH(k, grid, dim3((unsigned) Q4_GEMV_NT), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moevf_check() {
#define Q4_CHECK_MOE(T, P, DOWN)                                                                         \
    q4g_check_kernel(&q4k_moevf_entry<Q4_GEMV_NT, q4::T_##T, P, DOWN>, Q4_GEMV_NT,                        \
                     "q4k_moevf<256, " #T ", " #P ", " #DOWN ">");
#define Q4_CASE(T) Q4_CHECK_MOE(T, 1, false) Q4_CHECK_MOE(T, 2, false) Q4_CHECK_MOE(T, 1, true) Q4_CHECK_MOE(T, 2, true)
    Q4_WFTYPES(Q4_CASE)
    Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_MOE
}

void q4g_gemv_fast_q8_multi(q4g_stream_t s, const q4a_mm * a, int n, int prec) {
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    if (n < 2 || n > 4) {
        for (int i = 0; i < n; ++i) q4g_gemv_fast(s, a[i], prec, 0, 0, 0);
        return;
    }
#if defined(Q4_GPU_CUDA)
    bool all_w32 = (prec == 1);
    for (int i = 0; i < n && all_w32; ++i) {
        if (!q4g_q8_p1_w32_ok(a[i], prec)) all_w32 = false;
    }
    if (all_w32) {
        const int g0  = (a[0].w.n_out + 3) / 4;
        const int g1  = (a[1].w.n_out + 3) / 4;
        const int g2  = (n > 2) ? ((a[2].w.n_out + 3) / 4) : 0;
        const int g3  = (n > 3) ? ((a[3].w.n_out + 3) / 4) : 0;
        const int b1  = g0;
        const int b2  = b1 + g1;
        const int b3  = b2 + g2;
        const int tot = b3 + g3;
        if (tot <= 0) return;
        const q4a_mm z{};
        const q4a_mm a2 = (n > 2) ? a[2] : z;
        const q4a_mm a3 = (n > 3) ? a[3] : z;
        Q4_LAUNCH((&q4k_gemvf_q8_p1_w32_multi_entry<128>), dim3((unsigned) tot), dim3(128u), 0u, s,
                  a[0], a[1], a2, a3, n, b1, b2, b3);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    const int g0 = (a[0].w.n_out + 7) / 8;
    const int g1 = (a[1].w.n_out + 7) / 8;
    const int g2 = (n > 2) ? ((a[2].w.n_out + 7) / 8) : 0;
    const int g3 = (n > 3) ? ((a[3].w.n_out + 7) / 8) : 0;
    const int b1 = g0;
    const int b2 = b1 + g1;
    const int b3 = b2 + g2;
    const int tot = b3 + g3;
    if (tot <= 0) return;
    const q4a_mm z{};
    const q4a_mm a2 = (n > 2) ? a[2] : z;
    const q4a_mm a3 = (n > 3) ? a[3] : z;
    if (prec == 2) {
        Q4_LAUNCH((&q4k_gemvf_direct_q8_r2_multi_entry<64, 2>), dim3((unsigned) tot), dim3(64u), 0u, s,
                  a[0], a[1], a2, a3, n, b1, b2, b3);
    } else {
        Q4_LAUNCH((&q4k_gemvf_direct_q8_r2_multi_entry<64, 1>), dim3((unsigned) tot), dim3(64u), 0u, s,
                  a[0], a[1], a2, a3, n, b1, b2, b3);
    }
    Q4G_CHECK(Q4G(GetLastError)());
#else
    for (int i = 0; i < n; ++i) q4g_gemv_fast(s, a[i], prec, 0, 0, 0);
#endif
}

void q4g_gemv_fast_check() {
#define Q4_CHECK_TC(T, TC, P)                                                                   \
    q4g_check_kernel(&q4k_gemvf_entry<Q4_GEMV_NT, q4::T_##T, TC, P>, Q4_GEMV_NT,                \
                     "q4k_gemvf<256, " #T ", " #TC ", " #P ">");
#define Q4_CASE(T)                                                                              \
    Q4_CHECK_TC(T, 1, 1) Q4_CHECK_TC(T, 2, 1) Q4_CHECK_TC(T, 4, 1) Q4_CHECK_TC(T, 8, 1)         \
    Q4_CHECK_TC(T, 1, 2) Q4_CHECK_TC(T, 2, 2) Q4_CHECK_TC(T, 4, 2) Q4_CHECK_TC(T, 8, 2)
    Q4_WFTYPES(Q4_CASE)
#undef Q4_CASE
#define Q4_CASE(T) Q4_CHECK_TC(T, 1, 1) Q4_CHECK_TC(T, 2, 1) Q4_CHECK_TC(T, 4, 1) Q4_CHECK_TC(T, 8, 1)
    Q4_WFFLOATS(Q4_CASE)
#undef Q4_CASE
#undef Q4_CHECK_TC
    q4g_check_kernel(&q4k_quantf_entry<Q4_GEMV_NT, 1>, Q4_GEMV_NT, "q4k_quantf<256, 1>");
    q4g_check_kernel(&q4k_quantf_entry<Q4_GEMV_NT, 2>, Q4_GEMV_NT, "q4k_quantf<256, 2>");
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
#define Q4_CHECK_DIRECT(T, P, TC, G)                                                                           \
    q4g_check_kernel(&q4k_gemvf_direct_entry<64, q4::T_##T, P, TC, G>, 64,                                     \
                     "q4k_gemvf_direct<64, " #T ", " #P ", " #TC ", " #G ">");
#define Q4_CHECK_DIRECT_T(T)                                                                                   \
    Q4_CHECK_DIRECT(T, 1, 1, 1) Q4_CHECK_DIRECT(T, 1, 2, 1) Q4_CHECK_DIRECT(T, 1, 4, 1) Q4_CHECK_DIRECT(T, 1, 8, 1) \
    Q4_CHECK_DIRECT(T, 2, 1, 1) Q4_CHECK_DIRECT(T, 2, 2, 1) Q4_CHECK_DIRECT(T, 2, 4, 1) Q4_CHECK_DIRECT(T, 2, 8, 1) \
    Q4_CHECK_DIRECT(T, 1, 1, 2) Q4_CHECK_DIRECT(T, 1, 2, 2) Q4_CHECK_DIRECT(T, 1, 4, 2) Q4_CHECK_DIRECT(T, 1, 8, 2) \
    Q4_CHECK_DIRECT(T, 2, 1, 2) Q4_CHECK_DIRECT(T, 2, 2, 2) Q4_CHECK_DIRECT(T, 2, 4, 2) Q4_CHECK_DIRECT(T, 2, 8, 2)
    Q4_CHECK_DIRECT_T(Q4_K)
    Q4_CHECK_DIRECT_T(Q5_K)
    Q4_CHECK_DIRECT_T(Q6_K)
    Q4_CHECK_DIRECT_T(Q8_0)
#undef Q4_CHECK_DIRECT_T
#undef Q4_CHECK_DIRECT
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r4_entry<64, 1, 1>, 64, "q4k_gemvf_direct_q6k_r4<64, 1, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r4_entry<64, 2, 1>, 64, "q4k_gemvf_direct_q6k_r4<64, 2, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r4_entry<64, 1, 2>, 64, "q4k_gemvf_direct_q6k_r4<64, 1, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r4_entry<64, 2, 2>, 64, "q4k_gemvf_direct_q6k_r4<64, 2, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_entry<64, 1, 1, 1>, 64, "q4k_gemvf_direct_q6k_r2<64, 1, 1, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_entry<64, 2, 1, 1>, 64, "q4k_gemvf_direct_q6k_r2<64, 2, 1, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_entry<64, 1, 1, 2>, 64, "q4k_gemvf_direct_q6k_r2<64, 1, 1, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_entry<64, 2, 1, 2>, 64, "q4k_gemvf_direct_q6k_r2<64, 2, 1, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 2, 1>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 1, 2, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 2, 1>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 2, 2, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 4, 1>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 1, 4, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 4, 1>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 2, 4, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 8, 1>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 1, 8, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 8, 1>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 2, 8, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 2, 2>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 1, 2, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 2, 2>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 2, 2, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 4, 2>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 1, 4, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 4, 2>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 2, 4, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 1, 8, 2>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 1, 8, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q6k_r2_lds_entry<128, 2, 8, 2>, 128, "q4k_gemvf_direct_q6k_r2_lds<128, 2, 8, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_entry<64, 1, 1>, 64, "q4k_gemvf_direct_q8_r2<64, 1, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_entry<64, 2, 1>, 64, "q4k_gemvf_direct_q8_r2<64, 2, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_entry<64, 1, 2>, 64, "q4k_gemvf_direct_q8_r2<64, 1, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_entry<64, 2, 2>, 64, "q4k_gemvf_direct_q8_r2<64, 2, 2>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_entry<64, 1, 4>, 64, "q4k_gemvf_direct_q8_r2<64, 1, 4>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_entry<64, 2, 4>, 64, "q4k_gemvf_direct_q8_r2<64, 2, 4>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_entry<64, 1, 8>, 64, "q4k_gemvf_direct_q8_r2<64, 1, 8>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_entry<64, 2, 8>, 64, "q4k_gemvf_direct_q8_r2<64, 2, 8>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_multi_entry<64, 1>, 64, "q4k_gemvf_direct_q8_r2_multi<64, 1>");
    q4g_check_kernel(&q4k_gemvf_direct_q8_r2_multi_entry<64, 2>, 64, "q4k_gemvf_direct_q8_r2_multi<64, 2>");
#endif
}
