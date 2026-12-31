// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// q4g_w12.cu - CUDA / HIP / emulation entry points and launchers for Wave 1 & Wave 2 GPU kernels (gpu/q4k_w12.h).

#include "q4k_w12.h"

#include <string>

constexpr int q4g_w12_moe_nt = 256;

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_router_512_entry(const q4a_router a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_router_512<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_side_decode_entry(const q4a_side_decode a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_side_decode<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_epilogue_ext_entry(const maya_epilogue_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_epilogue_ext<NT>(q4_item(), lds, d);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_CUDA_LB(NT, (TYPE == 11u || TYPE == 14u) ? 1 : 2)
q4k_moe_up_mixed_proj_entry(const q4a_moe_mixed_proj p) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_moe_up_mixed_proj<NT, TYPE>(q4_item(), lds, p);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kda_reg64_entry(const maya_kda_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kda_reg64<NT>(q4_item(), lds, d);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_kda_gen_entry(const maya_kda_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_kda_gen<NT>(q4_item(), lds, d);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mla_decode_entry(const maya_mla_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mla_decode<NT>(q4_item(), lds, d);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_mla_prefill_entry(const maya_mla_desc d) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_mla_prefill<NT>(q4_item(), lds, d);
}

namespace {

void launch_moe_mixed_proj(q4g_stream_t s, const q4a_moe_mixed_proj & p, dim3 grid, uint32_t type) {
    void (*k)(const q4a_moe_mixed_proj) = nullptr;
    switch (type) {
#define Q4W_CASE_MIXED(T)                                                                    \
    case q4::T_##T:                                                                          \
        k = &q4k_moe_up_mixed_proj_entry<q4g_w12_moe_nt, q4::T_##T>;                         \
        break;
        Q4_WTYPES(Q4W_CASE_MIXED)
#undef Q4W_CASE_MIXED
        default:
            throw q4::error("moe_up_mixed: no decoder for type " + std::to_string(type));
    }
    Q4_LAUNCH(k, grid, dim3((unsigned) q4g_w12_moe_nt), 0u, s, p);
    Q4G_CHECK(Q4G(GetLastError)());
}

}  // namespace

void q4g_router_512(q4g_stream_t s, const q4a_router & a) {
    q4a_check_router(a);
    if (!q4g_router_512_supported(a)) {
        q4g_router(s, a);
        return;
    }
    auto * const k   = &q4k_router_512_entry<q4k_router_512_nt>;
    const size_t lds = q4a_router_512_lds(q4k_router_512_nt, a.k0);
    Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4k_router_512_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_side_decode(q4g_stream_t s, const q4a_side_decode & a) {
    q4a_check_side_decode(a);
    if (a.n_rows == 0u || a.values == 0u) {
        return;
    }
    auto * const   k  = &q4k_side_decode_entry<q4k_side_decode_nt>;
    const unsigned gx = (unsigned) ((a.values + (uint32_t) q4k_side_decode_nt - 1u) / (uint32_t) q4k_side_decode_nt);
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.n_rows, 1u), dim3((unsigned) q4k_side_decode_nt), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_epilogue_ext(q4g_stream_t s, const maya_epilogue_desc & d) {
    q4a_check_epilogue_ext(d);
    auto * const   k  = &q4k_epilogue_ext_entry<q4k_epilogue_nt>;
    const unsigned gx = (unsigned) ((d.cols + (uint32_t) q4k_epilogue_nt - 1u) / (uint32_t) q4k_epilogue_nt);
    const unsigned gy = (unsigned) (d.rows < 65535u ? d.rows : 65535u);
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4k_epilogue_nt), 0u, s, d);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_moe_up_mixed(q4g_stream_t s, const q4a_moe & a, int32_t clamp_mode, float clamp_lo, float clamp_hi) {
    q4a_check_moe_mixed(a, false);
    if (clamp_mode != 0 && !(clamp_lo <= clamp_hi)) {
        throw q4::error("moe_up_mixed: clamp_lo must be <= clamp_hi");
    }
    if (a.k_il == 0) {
        return;
    }
    const dim3         grid((unsigned) ((a.n_ff + 15) / 16), (unsigned) a.k_il, (unsigned) a.T);
    q4a_moe_mixed_proj p{};
    p.a          = a;
    p.use_slots  = 0;
    p.clamp_mode = clamp_mode;
    p.clamp_lo   = clamp_lo;
    p.clamp_hi   = clamp_hi;

    p.phase = 0;
    launch_moe_mixed_proj(s, p, grid, a.gate.type);
    p.phase = 1;
    launch_moe_mixed_proj(s, p, grid, a.up.type);
}

void q4g_moe_up_slots_mixed(q4g_stream_t s, const q4a_moe & a, int32_t clamp_mode, float clamp_lo, float clamp_hi) {
    q4a_check_moe_mixed(a, true);
    if (clamp_mode != 0 && !(clamp_lo <= clamp_hi)) {
        throw q4::error("moe_up_slots_mixed: clamp_lo must be <= clamp_hi");
    }
    if (a.k_il == 0) {
        return;
    }
    const dim3         grid((unsigned) ((a.n_ff + 15) / 16), (unsigned) (a.T * a.k_il), 1u);
    q4a_moe_mixed_proj p{};
    p.a          = a;
    p.use_slots  = 1;
    p.clamp_mode = clamp_mode;
    p.clamp_lo   = clamp_lo;
    p.clamp_hi   = clamp_hi;

    p.phase = 0;
    launch_moe_mixed_proj(s, p, grid, a.gate.type);
    p.phase = 1;
    launch_moe_mixed_proj(s, p, grid, a.up.type);
}

void q4g_kda_ext(q4g_stream_t s, const maya_kda_desc & d) {
    q4a_check_kda_ext(d);
    if (d.head_dim <= 64u) {
        auto * const k   = &q4k_kda_reg64_entry<q4k_kda_reg_nt>;
        const size_t lds = q4a_kda_lds(q4k_kda_reg_nt, d.head_dim);
        Q4_LAUNCH(k, dim3((unsigned) d.n_head, 1u, 1u), dim3((unsigned) q4k_kda_reg_nt), lds, s, d);
    } else {
        auto * const k   = &q4k_kda_gen_entry<q4k_kda_gen_nt>;
        const size_t lds = q4a_kda_lds(q4k_kda_gen_nt, d.head_dim);
        Q4_LAUNCH(k, dim3((unsigned) d.n_head, 1u, 1u), dim3((unsigned) q4k_kda_gen_nt), lds, s, d);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mla_decode(q4g_stream_t s, const maya_mla_desc & d) {
    q4a_check_mla_ext(d);
    auto * const k   = &q4k_mla_decode_entry<q4k_mla_nt>;
    const size_t lds = q4a_mla_decode_lds(q4k_mla_nt, d);
    Q4_LAUNCH(k, dim3((unsigned) d.n_head, (unsigned) d.tokens, 1u), dim3((unsigned) q4k_mla_nt), lds, s, d);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mla_prefill(q4g_stream_t s, const maya_mla_desc & d) {
    q4a_check_mla_ext(d);
    if (q4a_mla_prefill_lds(q4k_mla_nt, d) > (size_t) Q4_LDS_MAX) {
        q4g_mla_decode(s, d);
        return;
    }
    auto * const   k  = &q4k_mla_prefill_entry<q4k_mla_nt>;
    const size_t   lds = q4a_mla_prefill_lds(q4k_mla_nt, d);
    const unsigned gy = (unsigned) ((d.tokens + q4k_mla_pf_bq - 1u) / q4k_mla_pf_bq);
    Q4_LAUNCH(k, dim3((unsigned) d.n_head, gy, 1u), dim3((unsigned) q4k_mla_nt), lds, s, d);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_mla_ext(q4g_stream_t s, const maya_mla_desc & d) {
    if (q4g_mla_prefill_supported(d)) {
        q4g_mla_prefill(s, d);
    } else {
        q4g_mla_decode(s, d);
    }
}

void q4g_w12_check() {
    q4g_check_kernel(&q4k_router_512_entry<q4k_router_512_nt>, q4k_router_512_nt, "q4k_router_512<256>");
    q4g_check_kernel(&q4k_side_decode_entry<q4k_side_decode_nt>, q4k_side_decode_nt, "q4k_side_decode<256>");
    q4g_check_kernel(&q4k_epilogue_ext_entry<q4k_epilogue_nt>, q4k_epilogue_nt, "q4k_epilogue_ext<256>");
    q4g_check_kernel(&q4k_kda_reg64_entry<q4k_kda_reg_nt>, q4k_kda_reg_nt, "q4k_kda_reg64<64>");
    q4g_check_kernel(&q4k_kda_gen_entry<q4k_kda_gen_nt>, q4k_kda_gen_nt, "q4k_kda_gen<128>");
    q4g_check_kernel(&q4k_mla_decode_entry<q4k_mla_nt>, q4k_mla_nt, "q4k_mla_decode<256>");
    q4g_check_kernel(&q4k_mla_prefill_entry<q4k_mla_nt>, q4k_mla_nt, "q4k_mla_prefill<256>");
#define Q4W_CHK_MIXED(T)                                                                         \
    q4g_check_kernel(&q4k_moe_up_mixed_proj_entry<q4g_w12_moe_nt, q4::T_##T>, q4g_w12_moe_nt,    \
                     "q4k_moe_up_mixed_proj<256, " #T ">");
    Q4_WTYPES(Q4W_CHK_MIXED)
#undef Q4W_CHK_MIXED
}
