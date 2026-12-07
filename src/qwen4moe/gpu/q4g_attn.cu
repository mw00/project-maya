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

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_ex_fast_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_ex_fast<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_merge_fast_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_merge_fast<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_prefill_tc_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_prefill_tc<NT>(q4_item(), lds, a);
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

void q4g_attn_ex_fast(q4g_stream_t s, const q4a_attn & a0) {
    q4k_attn_kv_check(a0.kv, "attn_ex_fast");
    const int grp = a0.nh / a0.kv.nkv;
    if (a0.kv.hd != 256 || a0.nh % a0.kv.nkv != 0 || grp < 1 || grp > 8 || a0.ns_max < 1 || a0.ns_max > 64 ||
        a0.seq.step == nullptr || a0.seq.T_cap < 1 || a0.q == nullptr || a0.gate == nullptr || a0.part == nullptr ||
        a0.out == nullptr || (a0.kp > 0 && (!a0.pools || !a0.n_sel || a0.ld_pools < 1))) {
        throw q4::error("q4g_attn_ex_fast: bad arguments");
    }
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += q4a_attn_ta) {
        q4a_attn  a = a0;
        const int n = a0.seq.T_cap - t0 < q4a_attn_ta ? a0.seq.T_cap - t0 : q4a_attn_ta;
        a.t0        = t0;
        {
            auto * k = &q4k_attn_ex_fast_entry<q4k_attn_ex_fast_nt>;
            Q4_LAUNCH(k, dim3((unsigned) a.ns_max, (unsigned) a.kv.nkv, (unsigned) n),
                      dim3((unsigned) q4k_attn_ex_fast_nt), (size_t) q4k_attn_ex_fast_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
        {
            auto * k = &q4k_attn_merge_fast_entry<q4k_attn_ex_fast_nt>;
            Q4_LAUNCH(k, dim3((unsigned) a.nh, (unsigned) n, 1u), dim3((unsigned) q4k_attn_ex_fast_nt),
                      64u * sizeof(float), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

bool q4g_attn_prefill_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return true;
#else
    return false;
#endif
}

void q4g_attn_prefill(q4g_stream_t s, const q4a_attn & a) {
    q4k_attn_kv_check(a.kv, "attn_prefill");
    if (a.kv.hd != 256 || a.nh < 1 || a.nh % a.kv.nkv != 0 || a.kp != 0 || a.kv.cell_pos != nullptr ||
        a.seq.step == nullptr || a.seq.T_cap < 1 || a.q == nullptr || a.gate == nullptr || a.out == nullptr) {
        throw q4::error("q4g_attn_prefill: bad arguments");
    }
    const unsigned gx = (unsigned) ((a.seq.T_cap + 15) / 16);
    auto *         k  = &q4k_attn_prefill_tc_entry<q4k_attn_pf_nt>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.nh, 1u), dim3((unsigned) q4k_attn_pf_nt), (size_t) q4k_attn_prefill_lds(), s, a);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_attn_check() {
    q4g_check_kernel(&q4k_attn_prep_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn_prep<256>");
    q4g_check_kernel(&q4k_attn_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn<256>");
    q4g_check_kernel(&q4k_attn_merge_entry<q4g_attn_nt>, q4g_attn_nt, "q4k_attn_merge<256>");
    q4g_check_kernel(&q4k_attn_ex_fast_entry<q4k_attn_ex_fast_nt>, q4k_attn_ex_fast_nt, "q4k_attn_ex_fast<256>");
    q4g_check_kernel(&q4k_attn_merge_fast_entry<q4k_attn_ex_fast_nt>, q4k_attn_ex_fast_nt, "q4k_attn_merge_fast<256>");
    q4g_check_kernel(&q4k_attn_prefill_tc_entry<q4k_attn_pf_nt>, q4k_attn_pf_nt, "q4k_attn_prefill_tc<256>");
    q4g_prefer_smem(&q4k_attn_prefill_tc_entry<q4k_attn_pf_nt>);
}
