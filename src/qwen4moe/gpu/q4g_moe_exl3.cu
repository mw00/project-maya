// Project Maya - qwen4moe
//
// gpu/q4g_moe_exl3.cu - launchers for the fast fused EXL3 MUL1 MoE + router pipeline (gpu/q4k_moe_exl3.h).
#include "q4k_moe_exl3.h"

#include "../q4_gguf.h"

#include <string>

template <int NT, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_route_gemv_f16_entry(const q4a_moe_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_route_gemv_f16<NT, TC>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_route_fast_entry(const q4a_moe_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_route_fast<NT>(q4_item(), lds, a);
}

template <int NT, int K, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_dp4a_a_entry(const q4a_moe_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_dp4a_a<NT, K, TC>(q4_item(), lds, a);
}

template <int NT, int K, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_dp4a_b_entry(const q4a_moe_exl3 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_dp4a_b<NT, K, TC>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_cpu_merge_entry(const q4a_moe_exl3 a) {
    q4k_moe_cpu_merge<NT>(q4_item(), a);
}

using q4k_moe_exl3_fn = void (*)(const q4a_moe_exl3);

q4k_moe_exl3_fn q4k_route_gemv_kernel(int tc) {
    switch (tc) {
        case 1: return &q4k_route_gemv_f16_entry<q4k_moe_exl3_gemv_nt, 1>;
        case 2: return &q4k_route_gemv_f16_entry<q4k_moe_exl3_gemv_nt, 2>;
        case 4: return &q4k_route_gemv_f16_entry<q4k_moe_exl3_gemv_nt, 4>;
        default: return &q4k_route_gemv_f16_entry<q4k_moe_exl3_gemv_nt, 8>;
    }
}

template <int K> q4k_moe_exl3_fn q4k_moe_dp4a_a_kernel_k(int tc) {
    switch (tc) {
        case 1: return &q4k_moe_dp4a_a_entry<q4k_moe_exl3_stage_nt, K, 1>;
        case 2: return &q4k_moe_dp4a_a_entry<q4k_moe_exl3_stage_nt, K, 2>;
        default: return &q4k_moe_dp4a_a_entry<q4k_moe_exl3_stage_nt, K, 4>;
    }
}

q4k_moe_exl3_fn q4k_moe_dp4a_a_kernel(int K, int tc) {
    switch (K) {
        case 1: return q4k_moe_dp4a_a_kernel_k<1>(tc);
        case 2: return q4k_moe_dp4a_a_kernel_k<2>(tc);
        case 3: return q4k_moe_dp4a_a_kernel_k<3>(tc);
        case 4: return q4k_moe_dp4a_a_kernel_k<4>(tc);
    }
    throw q4::error("q4g_moe_exl3_fast: Stage A supports K = 1..4");
}

template <int K> q4k_moe_exl3_fn q4k_moe_dp4a_b_kernel_k(int tc) {
    switch (tc) {
        case 1: return &q4k_moe_dp4a_b_entry<q4k_moe_exl3_stage_nt, K, 1>;
        case 2: return &q4k_moe_dp4a_b_entry<q4k_moe_exl3_stage_nt, K, 2>;
        default: return &q4k_moe_dp4a_b_entry<q4k_moe_exl3_stage_nt, K, 4>;
    }
}

q4k_moe_exl3_fn q4k_moe_dp4a_b_kernel(int K, int tc) {
    switch (K) {
        case 1: return q4k_moe_dp4a_b_kernel_k<1>(tc);
        case 2: return q4k_moe_dp4a_b_kernel_k<2>(tc);
        case 3: return q4k_moe_dp4a_b_kernel_k<3>(tc);
        case 4: return q4k_moe_dp4a_b_kernel_k<4>(tc);
    }
    throw q4::error("q4g_moe_exl3_fast: Stage B supports K = 1..4");
}

void q4g_moe_exl3_fast(q4g_stream_t s, const q4a_moe_exl3 & a) {
    if (a.T <= 0) {
        return;
    }
    const int spt = a.k_il + (a.has_sh ? 1 : 0);
    if (a.T > 8 || a.ne < a.k0 || a.ne > 256 || a.k0 < 1 || a.k0 > 8 || a.k_il < 1 || a.k_il > a.k0 ||
        a.T * spt > q4a_moe_exl3_max_slots || (a.n_embd & 127) != 0 || (a.n_ff & 127) != 0 || a.K_gu < 1 ||
        a.K_gu > 4 || a.K_d < 1 || a.K_d > 4 || a.x == nullptr || a.gate_inp == nullptr || a.out == nullptr ||
        a.logits == nullptr || a.meta == nullptr || a.wts == nullptr || a.gu_g == nullptr || a.gu_u == nullptr ||
        a.act_had == nullptr || a.d_out == nullptr) {
        throw q4::error("q4g_moe_exl3_fast: bad arguments");
    }
    const int      tc     = a.T <= 1 ? 1 : a.T <= 2 ? 2 : a.T <= 4 ? 4 : 8;
    const int      n_rows = a.ne + (a.has_sh ? 1 : 0);
    const unsigned gx_g   = (unsigned) ((n_rows + 3) / 4);
    auto *         kg     = q4k_route_gemv_kernel(tc);
    Q4_LAUNCH(kg, dim3(gx_g, 1u, 1u), dim3((unsigned) q4k_moe_exl3_gemv_nt), 8u * sizeof(float), s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    const size_t lds_r = ((size_t) (q4a_moe_exl3_max_slots * 2 + 4 + 64) * sizeof(int32_t) + 15u) & ~(size_t) 15u;
    auto *       kr    = &q4k_moe_route_fast_entry<q4k_moe_exl3_route_nt>;
    Q4_LAUNCH(kr, dim3(1u, 1u, 1u), dim3((unsigned) q4k_moe_exl3_route_nt), lds_r, s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    const int      tc_m     = a.T <= 1 ? 1 : a.T <= 2 ? 2 : 4;
    const int      max_runs = a.T * a.k_il + (a.has_sh ? 1 : 0);
    const unsigned gx_a     = (unsigned) (max_runs * 2 * (a.n_ff >> 7));
    auto *         ka       = q4k_moe_dp4a_a_kernel(a.K_gu, tc_m);
    Q4_LAUNCH(ka, dim3(gx_a, 1u, 1u), dim3((unsigned) q4k_moe_exl3_stage_nt), q4k_moe_dp4a_a_lds(a.T), s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    const unsigned gx_b = (unsigned) (max_runs * (a.n_embd >> 7));
    auto *         kb   = q4k_moe_dp4a_b_kernel(a.K_d, tc_m);
    Q4_LAUNCH(kb, dim3(gx_b, 1u, 1u), dim3((unsigned) q4k_moe_exl3_stage_nt), q4k_moe_dp4a_b_lds(a.T), s, a);
    Q4G_CHECK(Q4G(GetLastError)());

    if (a.cpu_mask != nullptr && a.cpu_rpc != nullptr) {
        auto * km = &q4k_moe_cpu_merge_entry<q4k_moe_exl3_route_nt>;
        Q4_LAUNCH(km, dim3(1u, 1u, 1u), dim3((unsigned) q4k_moe_exl3_route_nt), 0u, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_route_entry(const q4a_moe_exl3_prefill a) {
    q4k_moe_prefill_route<NT>(q4_item(), nullptr, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_plan_entry(const q4a_moe_exl3_prefill a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_prefill_plan<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_plan_subset_entry(const q4a_moe_exl3_prefill a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_prefill_plan_subset<NT>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_scatter_entry(const q4a_moe_exl3_prefill a) {
    q4k_moe_prefill_scatter<NT>(q4_item(), nullptr, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_had_x_i8_entry(const q4a_moe_exl3_prefill a) {
    q4k_moe_prefill_had_x_i8<NT>(q4_item(), nullptr, a);
}

template <int NT, int K>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_a_entry(const q4a_moe_exl3_prefill a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_prefill_a<NT, K>(q4_item(), lds, a);
}

template <int NT, int K>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_b_entry(const q4a_moe_exl3_prefill a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_prefill_b<NT, K>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_cpu_scatter_entry(const q4a_moe_exl3_prefill a) {
    q4k_moe_prefill_cpu_scatter<NT>(q4_item(), nullptr, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_combine_entry(const q4a_moe_exl3_prefill a) {
    q4k_moe_prefill_combine<NT>(q4_item(), nullptr, a);
}

template <int NT, int K>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_a_i8_entry(const q4a_moe_exl3_prefill a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_prefill_a_i8<NT, K>(q4_item(), lds, a);
}

template <int NT, int K>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_b_i8_entry(const q4a_moe_exl3_prefill a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_prefill_b_i8<NT, K>(q4_item(), lds, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_cpu_scatter_f16_entry(const q4a_moe_exl3_prefill a) {
    q4k_moe_prefill_cpu_scatter_f16<NT>(q4_item(), nullptr, a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_moe_prefill_combine_f16_entry(const q4a_moe_exl3_prefill a) {
    q4k_moe_prefill_combine_f16<NT>(q4_item(), nullptr, a);
}

using q4k_moe_pf_fn = void (*)(const q4a_moe_exl3_prefill);

static q4k_moe_pf_fn q4k_moe_prefill_a_i8_kernel(int K) {
    switch (K) {
        case 1: return &q4k_moe_prefill_a_i8_entry<q4k_moe_pf_nt, 1>;
        case 2: return &q4k_moe_prefill_a_i8_entry<q4k_moe_pf_nt, 2>;
        case 3: return &q4k_moe_prefill_a_i8_entry<q4k_moe_pf_nt, 3>;
        case 4: return &q4k_moe_prefill_a_i8_entry<q4k_moe_pf_nt, 4>;
        case 5: return &q4k_moe_prefill_a_i8_entry<q4k_moe_pf_nt, 5>;
        case 6: return &q4k_moe_prefill_a_i8_entry<q4k_moe_pf_nt, 6>;
        case 7: return &q4k_moe_prefill_a_i8_entry<q4k_moe_pf_nt, 7>;
        case 8: return &q4k_moe_prefill_a_i8_entry<q4k_moe_pf_nt, 8>;
    }
    throw q4::error("q4g_moe_exl3_prefill: Stage A i8 supports K = 1..8");
}

static q4k_moe_pf_fn q4k_moe_prefill_b_i8_kernel(int K) {
    switch (K) {
        case 1: return &q4k_moe_prefill_b_i8_entry<q4k_moe_pf_nt, 1>;
        case 2: return &q4k_moe_prefill_b_i8_entry<q4k_moe_pf_nt, 2>;
        case 3: return &q4k_moe_prefill_b_i8_entry<q4k_moe_pf_nt, 3>;
        case 4: return &q4k_moe_prefill_b_i8_entry<q4k_moe_pf_nt, 4>;
        case 5: return &q4k_moe_prefill_b_i8_entry<q4k_moe_pf_nt, 5>;
        case 6: return &q4k_moe_prefill_b_i8_entry<q4k_moe_pf_nt, 6>;
        case 7: return &q4k_moe_prefill_b_i8_entry<q4k_moe_pf_nt, 7>;
        case 8: return &q4k_moe_prefill_b_i8_entry<q4k_moe_pf_nt, 8>;
    }
    throw q4::error("q4g_moe_exl3_prefill: Stage B i8 supports K = 1..8");
}

static bool q4g_moe_pf_i8_ready() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static int ok = -1;
    if (ok < 0) {
        ok = 0;
        int dev = 0, maj = 0;
        if (Q4G(GetDevice)(&dev) == Q4G(Success) &&
            Q4G(DeviceGetAttribute)(&maj, Q4G(DevAttrComputeCapabilityMajor), dev) == Q4G(Success) && maj >= 8) {
            Q4G(FuncAttributes) f{};
            if (Q4G(FuncGetAttributes)(&f, (const void *) &q4k_moe_prefill_a_i8_entry<q4k_moe_pf_nt, 4>) ==
                    Q4G(Success) &&
                f.binaryVersion >= 80) {
                ok = 1;
            }
        }
    }
    return ok == 1;
#else
    return false;
#endif
}

static q4k_moe_pf_fn q4k_moe_prefill_a_kernel(int K) {
    switch (K) {
        case 1: return &q4k_moe_prefill_a_entry<q4k_moe_pf_nt, 1>;
        case 2: return &q4k_moe_prefill_a_entry<q4k_moe_pf_nt, 2>;
        case 3: return &q4k_moe_prefill_a_entry<q4k_moe_pf_nt, 3>;
        case 4: return &q4k_moe_prefill_a_entry<q4k_moe_pf_nt, 4>;
        case 5: return &q4k_moe_prefill_a_entry<q4k_moe_pf_nt, 5>;
        case 6: return &q4k_moe_prefill_a_entry<q4k_moe_pf_nt, 6>;
        case 7: return &q4k_moe_prefill_a_entry<q4k_moe_pf_nt, 7>;
        case 8: return &q4k_moe_prefill_a_entry<q4k_moe_pf_nt, 8>;
    }
    throw q4::error("q4g_moe_exl3_prefill: Stage A supports K = 1..8");
}

static q4k_moe_pf_fn q4k_moe_prefill_b_kernel(int K) {
    switch (K) {
        case 1: return &q4k_moe_prefill_b_entry<q4k_moe_pf_nt, 1>;
        case 2: return &q4k_moe_prefill_b_entry<q4k_moe_pf_nt, 2>;
        case 3: return &q4k_moe_prefill_b_entry<q4k_moe_pf_nt, 3>;
        case 4: return &q4k_moe_prefill_b_entry<q4k_moe_pf_nt, 4>;
        case 5: return &q4k_moe_prefill_b_entry<q4k_moe_pf_nt, 5>;
        case 6: return &q4k_moe_prefill_b_entry<q4k_moe_pf_nt, 6>;
        case 7: return &q4k_moe_prefill_b_entry<q4k_moe_pf_nt, 7>;
        case 8: return &q4k_moe_prefill_b_entry<q4k_moe_pf_nt, 8>;
    }
    throw q4::error("q4g_moe_exl3_prefill: Stage B supports K = 1..8");
}

bool q4g_moe_exl3_prefill_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return true;
#else
    return false;
#endif
}

void q4g_moe_exl3_prefill(q4g_stream_t s, const q4a_moe_exl3_prefill & a) {
    if (a.T <= 0) {
        return;
    }
    if (a.ne < a.k0 || a.ne > 256 || a.k0 < 1 || a.k0 > 8 || a.k_il < 1 || a.k_il > a.k0 || (a.n_embd & 127) != 0 ||
        (a.n_ff & 127) != 0 || a.K_gu < 1 || a.K_gu > 8 || a.K_d < 1 || a.K_d > 8 || a.x == nullptr ||
        a.logits == nullptr || a.out == nullptr || a.act_h == nullptr || a.d_out == nullptr || a.wts == nullptr ||
        a.sorted_wt == nullptr || a.exp_cnt == nullptr || a.exp_off == nullptr || a.exp_cur == nullptr ||
        a.tile_e == nullptr || a.tile_pos == nullptr || a.tile_m == nullptr || a.n_tiles == nullptr ||
        a.sel == nullptr || a.sorted_slot == nullptr || a.max_tiles <= 0) {
        throw q4::error("q4g_moe_exl3_prefill: bad arguments");
    }

    const bool use_i8 = q4g_moe_pf_i8_ready() && (47 * a.n_ff >= 2 * a.n_embd);

    if (a.phase == 0 || a.phase == 1) {
        Q4G_CHECK(Q4G(MemsetAsync)(a.exp_cnt, 0, (size_t) a.ne * sizeof(int32_t), s));

        const unsigned gx_r = (unsigned) ((a.T + 15) / 16);
        Q4_LAUNCH((&q4k_moe_prefill_route_entry<q4k_moe_pf_nt>), dim3(gx_r, 1u, 1u), dim3((unsigned) q4k_moe_pf_nt), 0u,
                  s, a);
        Q4G_CHECK(Q4G(GetLastError)());

        Q4_LAUNCH((&q4k_moe_prefill_plan_entry<q4k_moe_pf_nt>), dim3(1u, 1u, 1u), dim3((unsigned) q4k_moe_pf_nt),
                  (size_t) q4k_moe_pf_plan_lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());

        const int      S    = a.T * a.k_il;
        const unsigned gx_s = (unsigned) ((S + q4k_moe_pf_nt - 1) / q4k_moe_pf_nt);
        Q4_LAUNCH((&q4k_moe_prefill_scatter_entry<q4k_moe_pf_nt>), dim3(gx_s, 1u, 1u), dim3((unsigned) q4k_moe_pf_nt),
                  0u, s, a);
        Q4G_CHECK(Q4G(GetLastError)());

        if (use_i8) {
            Q4_LAUNCH((&q4k_moe_prefill_had_x_i8_entry<q4k_moe_pf_nt>),
                      dim3((unsigned) (a.n_embd >> 7), (unsigned) a.max_tiles, 1u), dim3((unsigned) q4k_moe_pf_nt),
                      0u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }

    if (a.phase == 4) {
        Q4_LAUNCH((&q4k_moe_prefill_plan_subset_entry<q4k_moe_pf_nt>), dim3(1u, 1u, 1u),
                  dim3((unsigned) q4k_moe_pf_nt), (size_t) q4k_moe_pf_plan_lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }

    if (a.phase == 0 || a.phase == 2 || a.phase == 4) {
        if (use_i8) {
            auto * ka = q4k_moe_prefill_a_i8_kernel(a.K_gu);
            Q4_LAUNCH(ka, dim3((unsigned) (a.n_ff >> 7), (unsigned) a.max_tiles, 1u), dim3((unsigned) q4k_moe_pf_nt),
                      q4k_moe_pf_a_i8_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());

            auto * kb = q4k_moe_prefill_b_i8_kernel(a.K_d);
            Q4_LAUNCH(kb, dim3((unsigned) (a.n_embd >> 7), (unsigned) a.max_tiles, 1u), dim3((unsigned) q4k_moe_pf_nt),
                      q4k_moe_pf_b_i8_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        } else {
            auto * ka = q4k_moe_prefill_a_kernel(a.K_gu);
            Q4_LAUNCH(ka, dim3((unsigned) (a.n_ff >> 7), (unsigned) a.max_tiles, 1u), dim3((unsigned) q4k_moe_pf_nt),
                      q4k_moe_pf_a_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());

            auto * kb = q4k_moe_prefill_b_kernel(a.K_d);
            Q4_LAUNCH(kb, dim3((unsigned) (a.n_embd >> 7), (unsigned) a.max_tiles, 1u), dim3((unsigned) q4k_moe_pf_nt),
                      q4k_moe_pf_b_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }

    if (a.phase == 0 || a.phase == 3) {
        if (a.cpu_n_slots > 0 && a.cpu_out_f16 != nullptr && a.cpu_out_slot != nullptr) {
            const int      nv_c = a.cpu_n_slots * (a.n_embd >> 2);
            const unsigned gx_h = (unsigned) ((nv_c + q4k_moe_pf_nt - 1) / q4k_moe_pf_nt);
            if (use_i8) {
                Q4_LAUNCH((&q4k_moe_prefill_cpu_scatter_f16_entry<q4k_moe_pf_nt>), dim3(gx_h, 1u, 1u),
                          dim3((unsigned) q4k_moe_pf_nt), 0u, s, a);
            } else {
                Q4_LAUNCH((&q4k_moe_prefill_cpu_scatter_entry<q4k_moe_pf_nt>), dim3(gx_h, 1u, 1u),
                          dim3((unsigned) q4k_moe_pf_nt), 0u, s, a);
            }
            Q4G_CHECK(Q4G(GetLastError)());
        }

        const int      n_vec = a.T * (a.n_embd >> 2);
        const unsigned gx_c  = (unsigned) ((n_vec + q4k_moe_pf_nt - 1) / q4k_moe_pf_nt);
        if (use_i8) {
            Q4_LAUNCH((&q4k_moe_prefill_combine_f16_entry<q4k_moe_pf_nt>), dim3(gx_c, 1u, 1u),
                      dim3((unsigned) q4k_moe_pf_nt), 0u, s, a);
        } else {
            Q4_LAUNCH((&q4k_moe_prefill_combine_entry<q4k_moe_pf_nt>), dim3(gx_c, 1u, 1u),
                      dim3((unsigned) q4k_moe_pf_nt), 0u, s, a);
        }
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_moe_exl3_check() {
    for (int tc : {1, 2, 4, 8}) {
        q4g_check_kernel(q4k_route_gemv_kernel(tc), q4k_moe_exl3_gemv_nt, "q4k_route_gemv_f16<128, TC>");
    }
    q4g_check_kernel(&q4k_moe_route_fast_entry<q4k_moe_exl3_route_nt>, q4k_moe_exl3_route_nt, "q4k_moe_route_fast<256>");
    q4g_check_kernel(&q4k_moe_cpu_merge_entry<q4k_moe_exl3_route_nt>, q4k_moe_exl3_route_nt, "q4k_moe_cpu_merge<256>");
    for (int K = 1; K <= 4; ++K) {
        for (int tc : {1, 2, 4}) {
            q4g_check_kernel(q4k_moe_dp4a_a_kernel(K, tc), q4k_moe_exl3_stage_nt, "q4k_moe_dp4a_a<128, K, TC>");
            q4g_check_kernel(q4k_moe_dp4a_b_kernel(K, tc), q4k_moe_exl3_stage_nt, "q4k_moe_dp4a_b<128, K, TC>");
        }
    }
    q4g_check_kernel(&q4k_moe_prefill_route_entry<q4k_moe_pf_nt>, q4k_moe_pf_nt, "q4k_moe_prefill_route<256>");
    q4g_check_kernel(&q4k_moe_prefill_plan_entry<q4k_moe_pf_nt>, q4k_moe_pf_nt, "q4k_moe_prefill_plan<256>");
    q4g_check_kernel(&q4k_moe_prefill_plan_subset_entry<q4k_moe_pf_nt>, q4k_moe_pf_nt, "q4k_moe_prefill_plan_subset<256>");
    q4g_check_kernel(&q4k_moe_prefill_scatter_entry<q4k_moe_pf_nt>, q4k_moe_pf_nt, "q4k_moe_prefill_scatter<256>");
    q4g_check_kernel(&q4k_moe_prefill_had_x_i8_entry<q4k_moe_pf_nt>, q4k_moe_pf_nt, "q4k_moe_prefill_had_x_i8<256>");
    q4g_check_kernel(&q4k_moe_prefill_cpu_scatter_entry<q4k_moe_pf_nt>, q4k_moe_pf_nt,
                     "q4k_moe_prefill_cpu_scatter<256>");
    q4g_check_kernel(&q4k_moe_prefill_combine_entry<q4k_moe_pf_nt>, q4k_moe_pf_nt, "q4k_moe_prefill_combine<256>");
    q4g_check_kernel(&q4k_moe_prefill_cpu_scatter_f16_entry<q4k_moe_pf_nt>, q4k_moe_pf_nt,
                     "q4k_moe_prefill_cpu_scatter_f16<256>");
    q4g_check_kernel(&q4k_moe_prefill_combine_f16_entry<q4k_moe_pf_nt>, q4k_moe_pf_nt,
                     "q4k_moe_prefill_combine_f16<256>");
    for (int K = 1; K <= 8; ++K) {
        q4g_check_kernel(q4k_moe_prefill_a_kernel(K), q4k_moe_pf_nt, "q4k_moe_prefill_a<256, K>");
        q4g_check_kernel(q4k_moe_prefill_b_kernel(K), q4k_moe_pf_nt, "q4k_moe_prefill_b<256, K>");
        q4g_prefer_smem(q4k_moe_prefill_a_kernel(K));
        q4g_prefer_smem(q4k_moe_prefill_b_kernel(K));
        q4g_check_kernel(q4k_moe_prefill_a_i8_kernel(K), q4k_moe_pf_nt, "q4k_moe_prefill_a_i8<256, K>");
        q4g_check_kernel(q4k_moe_prefill_b_i8_kernel(K), q4k_moe_pf_nt, "q4k_moe_prefill_b_i8<256, K>");
        q4g_prefer_smem(q4k_moe_prefill_a_i8_kernel(K));
        q4g_prefer_smem(q4k_moe_prefill_b_i8_kernel(K));
    }
}
