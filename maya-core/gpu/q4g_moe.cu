// Project Maya - Maya-Core
//
// q4g_moe.cu - the CUDA / HIP / emulation entry points and launchers of the MoE kernels (gpu/q4k_moe.h,
// docs/maya-core/GPU_DESIGN.md 4.7, row G7 of section 8). The SYCL twin is sycl/q4s_moe.cpp.
//
//   void q4g_router(q4g_stream_t s, const q4a_router & a);          grid (T), the router of every token
//   void q4g_moe_up(q4g_stream_t s, const q4a_moe & a);             grid (ceil(n_ff / 16), k_il, T)
//   void q4g_moe_down(q4g_stream_t s, const q4a_moe & a);           grid (ceil(n_embd / 16), T)
//   void q4g_moe_count(q4g_stream_t s, const q4a_moe & a);          grid (T), the dispatch's counts
//   void q4g_moe_scan(q4g_stream_t s, const q4a_moe & a);           grid (1), the prefix sums and tiles
//   void q4g_moe_fill(q4g_stream_t s, const q4a_moe & a);           grid (T), the slot lists
//   void q4g_moe_up_slots(q4g_stream_t s, const q4a_moe & a);       grid (ceil(n_ff / 16), T * k_il)
//   void q4g_moe_down_slots(q4g_stream_t s, const q4a_moe & a);     grid (ceil(n_embd / 16), T * k_il), into lane
//   void q4g_moe_combine(q4g_stream_t s, const q4a_moe & a);        grid (ceil(n_embd / 16), T), combine only
//   void q4g_moe_check();                                           at context creation (rule R4): every instance the
//                                                                   launchers use runs NT threads on this device
//
// The launchers check their arguments (q4a_check_* in the body header) and queue the kernel (Q4G_CHECK on the last
// error); a type without a decoder or a bad shape throws q4::error before anything is queued.

#include "q4k_moe.h"
#include "q4k_moe_pf_epi.h"

#include <string>

// the work-group sizes of the launches (rule R4: a launcher launches exactly its kernel's NT; multiple of 64)
constexpr int q4g_moe_nt      = 256;
constexpr int q4g_moe_small_nt = 64;

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_router_entry(const q4a_router a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_router<NT>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, (TYPE == 11u || TYPE == 14u) ? 1 : 2) q4k_moe_up_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_up<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, (TYPE == 11u || TYPE == 14u) ? 1 : 2) q4k_moe_down_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_down<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, (TYPE == 11u || TYPE == 14u) ? 1 : 2) q4k_moe_up_slots_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_up_slots<NT, TYPE>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_CUDA_LB(NT, (TYPE == 11u || TYPE == 14u) ? 1 : 2) q4k_moe_down_slots_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_down_slots<NT, TYPE>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_count_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_count<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_scan_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_scan<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_fill_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_fill<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_combine_entry(const q4a_moe a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_combine<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_pf_gather_x_entry(const q4a_moe_pf_epi a) {
    q4k_moe_pf_gather_x_body<NT>(q4_item(), a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_pf_swiglu_clamp_entry(const q4a_moe_pf_epi a) {
    q4k_moe_pf_swiglu_clamp_body<NT>(q4_item(), a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_pf_sqrelu_clamp_entry(const q4a_moe_pf_epi a) {
    q4k_moe_pf_sqrelu_clamp_body<NT>(q4_item(), a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_pf_ik2_situ_entry(const q4a_moe_pf_epi a) {
    q4k_moe_pf_ik2_situ_body<NT>(q4_item(), a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_pf_combine_entry(const q4a_moe_pf_epi a) {
    q4k_moe_pf_combine_body<NT>(q4_item(), a);
}

// the entry point a type runs on: the gate/up kernels on q4a_moe_gu_type(a), the down kernels on a.down.type
#define Q4M_ENTRY(entry, s, a, grid, type)                                            \
    do {                                                                              \
        void (*k_)(const q4a_moe) = nullptr;                                          \
        switch (type) {                                                               \
            Q4_WTYPES(Q4M_CASE_##entry)                                               \
            default:                                                                  \
                throw q4::error(#entry ": no decoder for type " + std::to_string(type)); \
        }                                                                             \
        Q4_LAUNCH(k_, grid, dim3((unsigned) q4g_moe_nt), 0, s, a);                    \
        Q4G_CHECK(Q4G(GetLastError)());                                               \
    } while (0)

#define Q4M_CASE_q4k_moe_up(type) \
    case q4::T_##type: k_ = &q4k_moe_up_entry<q4g_moe_nt, q4::T_##type>; break;
#define Q4M_CASE_q4k_moe_down(type) \
    case q4::T_##type: k_ = &q4k_moe_down_entry<q4g_moe_nt, q4::T_##type>; break;
#define Q4M_CASE_q4k_moe_up_slots(type) \
    case q4::T_##type: k_ = &q4k_moe_up_slots_entry<q4g_moe_nt, q4::T_##type>; break;
#define Q4M_CASE_q4k_moe_down_slots(type) \
    case q4::T_##type: k_ = &q4k_moe_down_slots_entry<q4g_moe_nt, q4::T_##type>; break;

void q4g_router(q4g_stream_t s, const q4a_router & a) {
    q4a_check_router(a);
    auto * k = &q4k_router_entry<q4g_moe_nt>;
    const size_t lds = q4a_router_lds(q4g_moe_nt, a.ne, a.k0, a.n_groups);
    Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4g_moe_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_up(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a);
    if (a.k_il == 0) {
        return;
    }
    const dim3 grid((unsigned) ((a.n_ff + 15) / 16), (unsigned) a.k_il, (unsigned) a.T);
    Q4M_ENTRY(q4k_moe_up, s, a, grid, q4a_moe_gu_type(a));
}

void q4g_moe_down(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a, false);
    if (a.k_il == 0) {
        return;
    }
    const dim3 grid((unsigned) ((a.n_embd + 15) / 16), (unsigned) a.T, 1u);
    Q4M_ENTRY(q4k_moe_down, s, a, grid, a.down.type);
}

void q4g_moe_count(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a, false);
    if (a.zero_counts) {
        Q4G_CHECK(Q4G(MemsetAsync)(a.counts, 0, (size_t) a.n_expert * sizeof(int32_t), s));
    }
    auto * k = &q4k_moe_count_entry<q4g_moe_small_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4g_moe_small_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_scan(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a, false);
    auto * k = &q4k_moe_scan_entry<q4g_moe_nt>;
    Q4_LAUNCH(k, dim3(1u), dim3((unsigned) q4g_moe_nt), q4k_moe_scan_lds(q4g_moe_nt), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_fill(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a, false);
    auto * k = &q4k_moe_fill_entry<q4g_moe_small_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4g_moe_small_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_up_slots(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a);
    if (a.k_il == 0) {
        return;
    }
    const dim3 grid((unsigned) ((a.n_ff + 15) / 16), (unsigned) (a.T * a.k_il), 1u);
    Q4M_ENTRY(q4k_moe_up_slots, s, a, grid, q4a_moe_gu_type(a));
}

void q4g_moe_down_slots(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe_dispatch(a, false);
    if (a.k_il == 0) {
        return;
    }
    const dim3 grid((unsigned) ((a.n_embd + 15) / 16), (unsigned) (a.T * a.k_il), 1u);
    Q4M_ENTRY(q4k_moe_down_slots, s, a, grid, a.down.type);
}

void q4g_moe_combine(q4g_stream_t s, const q4a_moe & a) {
    q4a_check_moe(a, false);
    if (a.k_il == 0) {
        return;
    }
    auto * k = &q4k_moe_combine_entry<q4g_moe_nt>;
    Q4_LAUNCH(k, dim3((unsigned) ((a.n_embd + 15) / 16), (unsigned) a.T, 1u), dim3((unsigned) q4g_moe_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_pf_bucket(q4g_stream_t s, const int32_t * sel, int32_t lsel, int32_t T, int32_t k0, int32_t k_il,
                       int32_t n_expert, int32_t * counts, int32_t * tiles, int32_t * bucket, int32_t n_tiles) {
    q4a_moe a{};
    a.T           = T;
    a.k0          = k0;
    a.k_il        = k_il;
    a.n_expert    = n_expert;
    a.sel         = sel;
    a.lsel        = lsel;
    a.counts      = counts;
    a.tiles       = tiles;
    a.bucket      = bucket;
    a.n_tiles     = n_tiles;
    a.zero_counts = 1;
    Q4G_CHECK(Q4G(MemsetAsync)(a.counts, 0, (size_t) n_expert * sizeof(int32_t), s));
    Q4_LAUNCH((&q4k_moe_count_entry<q4g_moe_small_nt>), dim3((unsigned) T), dim3((unsigned) q4g_moe_small_nt), 0, s, a);
    Q4_LAUNCH((&q4k_moe_scan_entry<q4g_moe_nt>), dim3(1u), dim3((unsigned) q4g_moe_nt), q4k_moe_scan_lds(q4g_moe_nt), s, a);
    Q4_LAUNCH((&q4k_moe_fill_entry<q4g_moe_small_nt>), dim3((unsigned) T), dim3((unsigned) q4g_moe_small_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_pf_gather_x(q4g_stream_t s, const q4a_moe_pf_epi & a) {
    if (a.T <= 0 || a.k0 <= 0 || a.n_in <= 0) return;
    const dim3 grid((unsigned) ((a.n_in + q4g_moe_nt - 1) / q4g_moe_nt), (unsigned) (a.T * a.k0), 1u);
    Q4_LAUNCH((&q4k_moe_pf_gather_x_entry<q4g_moe_nt>), grid, dim3((unsigned) q4g_moe_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_pf_swiglu_clamp(q4g_stream_t s, const q4a_moe_pf_epi & a) {
    if (a.T <= 0 || a.n_out <= 0) return;
    const dim3 grid((unsigned) ((a.n_out + q4g_moe_nt - 1) / q4g_moe_nt), (unsigned) a.T, 1u);
    Q4_LAUNCH((&q4k_moe_pf_swiglu_clamp_entry<q4g_moe_nt>), grid, dim3((unsigned) q4g_moe_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_pf_sqrelu_clamp(q4g_stream_t s, const q4a_moe_pf_epi & a) {
    if (a.T <= 0 || a.n_out <= 0) return;
    const dim3 grid((unsigned) ((a.n_out + q4g_moe_nt - 1) / q4g_moe_nt), (unsigned) a.T, 1u);
    Q4_LAUNCH((&q4k_moe_pf_sqrelu_clamp_entry<q4g_moe_nt>), grid, dim3((unsigned) q4g_moe_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_pf_ik2_situ(q4g_stream_t s, const q4a_moe_pf_epi & a) {
    if (a.T <= 0 || a.n_out <= 0) return;
    const dim3 grid((unsigned) ((a.n_out + q4g_moe_nt - 1) / q4g_moe_nt), (unsigned) a.T, 1u);
    Q4_LAUNCH((&q4k_moe_pf_ik2_situ_entry<q4g_moe_nt>), grid, dim3((unsigned) q4g_moe_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_pf_combine(q4g_stream_t s, const q4a_moe_pf_epi & a) {
    if (a.T <= 0 || a.k_il <= 0 || a.n_out <= 0) return;
    const dim3 grid((unsigned) ((a.n_out + q4g_moe_nt - 1) / q4g_moe_nt), (unsigned) a.T, 1u);
    Q4_LAUNCH((&q4k_moe_pf_combine_entry<q4g_moe_nt>), grid, dim3((unsigned) q4g_moe_nt), 0, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_check() {
    q4g_check_kernel(&q4k_router_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_router<256>");
    q4g_check_kernel(&q4k_moe_count_entry<q4g_moe_small_nt>, q4g_moe_small_nt, "q4k_moe_count<64>");
    q4g_check_kernel(&q4k_moe_scan_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_moe_scan<256>");
    q4g_check_kernel(&q4k_moe_fill_entry<q4g_moe_small_nt>, q4g_moe_small_nt, "q4k_moe_fill<64>");
    q4g_check_kernel(&q4k_moe_combine_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_moe_combine<256>");
    q4g_check_kernel(&q4k_moe_pf_gather_x_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_moe_pf_gather_x<256>");
    q4g_check_kernel(&q4k_moe_pf_swiglu_clamp_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_moe_pf_swiglu_clamp<256>");
    q4g_check_kernel(&q4k_moe_pf_sqrelu_clamp_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_moe_pf_sqrelu_clamp<256>");
    q4g_check_kernel(&q4k_moe_pf_ik2_situ_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_moe_pf_ik2_situ<256>");
    q4g_check_kernel(&q4k_moe_pf_combine_entry<q4g_moe_nt>, q4g_moe_nt, "q4k_moe_pf_combine<256>");
#define Q4_CASE_T(T)                                                                                       \
    q4g_check_kernel(&q4k_moe_up_entry<q4g_moe_nt, q4::T_##T>, q4g_moe_nt, "q4k_moe_up<256, " #T ">");    \
    q4g_check_kernel(&q4k_moe_down_entry<q4g_moe_nt, q4::T_##T>, q4g_moe_nt, "q4k_moe_down<256, " #T ">");\
    q4g_check_kernel(&q4k_moe_up_slots_entry<q4g_moe_nt, q4::T_##T>, q4g_moe_nt,                           \
                     "q4k_moe_up_slots<256, " #T ">");                                                    \
    q4g_check_kernel(&q4k_moe_down_slots_entry<q4g_moe_nt, q4::T_##T>, q4g_moe_nt,                         \
                     "q4k_moe_down_slots<256, " #T ">");
    Q4_WTYPES(Q4_CASE_T)
#undef Q4_CASE_T
}
