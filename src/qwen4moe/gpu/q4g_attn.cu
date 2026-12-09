// Project Maya - qwen4moe
//
// q4g_attn.cu - the CUDA / HIP / emulation entry points and launchers of the attention kernels (gpu/q4k_attn.h,
// docs/qwen4moe/GPU_DESIGN.md 4.8.2, 4.8.7). The SYCL twin is sycl/q4s_attn.cpp.
//
//   q4g_attn_prep(s, a)     q4k_attn_prep<256> on (ceil((nh + 2*nkv + ih)/16), T_cap)
//   q4g_attn(s, a, ta)      per sub-batch of ta <= 32 tokens: q4k_attn<256> on (ns_max, nkv, n), then
//                           q4k_attn_merge<256> on (nh, n)
//   q4g_attn_check()        at context creation (rule R4)
//
// Shapes are checked (q4::error) before anything is queued; the launches are checked with Q4G_CHECK.

#include "q4k_attn.h"

constexpr int q4g_attn_nt = 256;

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_prep_entry(const q4a_attn_prep a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_prep<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_merge_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_merge<NT>(q4_item(), lds, a);
}

void q4g_attn_prep(q4g_stream_t s, const q4a_attn_prep & a) {
    const uint64_t lds  = q4k_attn_prep_check(a);
    const int      rows = a.nh + 2 * a.kv.nkv + a.ih;
    {
        auto * k = &q4k_attn_prep_entry<q4g_attn_nt>;
        Q4_LAUNCH(k, dim3((unsigned) ((rows + 15) / 16), (unsigned) a.seq.T_cap, 1u),
                  dim3((unsigned) q4g_attn_nt), (size_t) lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_attn(q4g_stream_t s, const q4a_attn & a0, int ta) {
    const uint64_t lds = q4k_attn_args_check(a0, ta);
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_attn  a = a0;
        const int n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0        = t0;
        {
            auto * k = &q4k_attn_entry<q4g_attn_nt>;
            Q4_LAUNCH(k, dim3((unsigned) a.ns_max, (unsigned) a.kv.nkv, (unsigned) n),
                      dim3((unsigned) q4g_attn_nt), (size_t) lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
        {
            auto * k = &q4k_attn_merge_entry<q4g_attn_nt>;
            Q4_LAUNCH(k, dim3((unsigned) a.nh, (unsigned) n, 1u),
                      dim3((unsigned) q4g_attn_nt), (size_t) (q4a_attn_slots * 4), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

void q4g_attn_check() {
    q4g_check_kernel(&q4k_attn_prep_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn_prep<256>");
    q4g_check_kernel(&q4k_attn_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn<256>");
    q4g_check_kernel(&q4k_attn_merge_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn_merge<256>");
}
