// Project Maya - qwen4moe
//
// gpu/q4g_attn_fast.cu - CUDA / HIP / emulation launchers for fast T = 1 GQA attention and MoE router
// (gpu/q4k_attn_fast.h).
//
#include "q4k_attn_fast.h"

template <int NT, int GRP_C = 0, uint32_t KT_C = 0xffffffffu>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_fast_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_fast<NT, GRP_C, KT_C>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_fast_merge_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_fast_merge<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_router_fast_entry(const q4a_router a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_router_fast<NT>(q4_item(), lds, a);
}

void q4g_attn_fast(q4g_stream_t s, const q4a_attn & a0) {
    (void) q4k_attn_args_check(a0, a0.seq.T_cap);
    q4a_attn       a   = a0;
    a.t0               = 0;
    const uint64_t lds = q4k_attn_fast_lds(a.nh / a.kv.nkv);
    {
        const int grp = a.nh / a.kv.nkv;
        void (*k)(const q4a_attn) = &q4k_attn_fast_entry<q4k_attn_fast_nt, 0, 0xffffffffu>;
        if (grp == 8) {
            if (a.kv.kv_type == q4a_kv_q8_0) {
                k = &q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_q8_0>;
            } else if (a.kv.kv_type == q4a_kv_f16) {
                k = &q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_f16>;
            } else if (a.kv.kv_type == q4a_kv_f32) {
                k = &q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_f32>;
            }
        }
        Q4_LAUNCH(k, dim3((unsigned) q4a_attn_slots, (unsigned) a.kv.nkv, (unsigned) a.seq.T_cap),
                  dim3((unsigned) q4k_attn_fast_nt), (size_t) lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    {
        auto * k = &q4k_attn_fast_merge_entry<q4k_attn_fast_nt>;
        Q4_LAUNCH(k, dim3((unsigned) a.nh, (unsigned) a.seq.T_cap, 1u), dim3((unsigned) q4k_attn_fast_nt),
                  (size_t) (q4a_attn_slots * 4), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_router_fast(q4g_stream_t s, const q4a_router & a) {
    q4a_check_router(a);
    const size_t lds = (256u + 16u + 16u + 16u) * sizeof(float);
    auto *       k   = &q4k_router_fast_entry<q4k_attn_fast_nt>;
    Q4_LAUNCH(k, dim3((unsigned) a.T), dim3((unsigned) q4k_attn_fast_nt), lds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_attn_fast_check() {
    q4g_check_kernel(&q4k_attn_fast_entry<q4k_attn_fast_nt, 0, 0xffffffffu>, q4k_attn_fast_nt, "q4k_attn_fast<256>");
    q4g_check_kernel(&q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_q8_0>, q4k_attn_fast_nt, "q4k_attn_fast<256, 8, q8_0>");
    q4g_check_kernel(&q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_f16>, q4k_attn_fast_nt, "q4k_attn_fast<256, 8, f16>");
    q4g_check_kernel(&q4k_attn_fast_entry<q4k_attn_fast_nt, 8, q4a_kv_f32>, q4k_attn_fast_nt, "q4k_attn_fast<256, 8, f32>");
    q4g_check_kernel(&q4k_attn_fast_merge_entry<q4k_attn_fast_nt>, q4k_attn_fast_nt, "q4k_attn_fast_merge<256>");
    q4g_check_kernel(&q4k_router_fast_entry<q4k_attn_fast_nt>, q4k_attn_fast_nt, "q4k_router_fast<256>");
}
