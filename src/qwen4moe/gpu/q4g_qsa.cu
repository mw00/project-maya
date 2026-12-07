// Project Maya - qwen4moe
//
// q4g_qsa.cu - the CUDA / HIP / emulation entry points and launchers of the QSA indexer kernels (gpu/q4k_qsa.h,
// docs/qwen4moe/GPU_DESIGN.md 4.8.3, 4.8.5, 4.8.6). The SYCL twin is sycl/q4s_qsa.cpp.
//
//   q4g_qsa_pool(s, a, pools_cap)          q4k_qsa_pool<64> on (ceil(pools_cap/4)) when pools_cap > 0, then
//                                          q4k_qsa_tail<64> on (ceil(T_cap/4))
//   q4g_qsa_select(s, a, max_pools, ta)    per sub-batch of ta <= 32 tokens: q4k_qsa_score<256> on
//                                          (kpool_pad(max_pools)/64, n), then q4k_qsa_topk<512> on (n)
//   q4g_qsa_select_pf(s, a, max_pools, ...) Ampere sm_80+ Tensor-Core score + fast 256-thread top-k
//   q4g_qsa_check()                        at context creation (rule R4)

#include "q4k_qsa.h"

constexpr int q4g_qsa_pool_nt       = 64;
constexpr int q4g_qsa_score_nt      = 256;
constexpr int q4g_qsa_topk_nt       = 512;
constexpr int q4g_qsa_topk_fast_nt  = 256;

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_pool_entry(const q4a_qsa_pool a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_pool<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_tail_entry(const q4a_qsa_pool a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_tail<NT>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_score_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_score<NT>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_score_cu_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_score_cu<NT>(q4_item(), lds, a);
}
#endif

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_topk_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_topk<NT>(q4_item(), lds, a);
}

template <int NT, bool Q_SPLIT, bool K_Q8> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_score_tc_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_score_tc<NT, Q_SPLIT, K_Q8>(q4_item(), lds, a);
}

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_qsa_topk_fast_entry(const q4a_qsa_sel a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_qsa_topk_fast<NT>(q4_item(), lds, a);
}

void q4g_qsa_pool(q4g_stream_t s, const q4a_qsa_pool & a, int pools_cap) {
    const uint64_t lds = q4k_qsa_pool_check(a, pools_cap);
    if (pools_cap > 0) {
        auto * k = &q4k_qsa_pool_entry<q4g_qsa_pool_nt>;
        Q4_LAUNCH(k, dim3((unsigned) ((pools_cap + 3) / 4), 1u, 1u),
                  dim3((unsigned) q4g_qsa_pool_nt), (size_t) lds, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    {
        const unsigned tail_gx = (unsigned) ((a.seq.T_cap + 3) / 4);
        auto *         k       = &q4k_qsa_tail_entry<q4g_qsa_pool_nt>;
        Q4_LAUNCH(k, dim3(tail_gx > 0u ? tail_gx : 1u, 1u, 1u), dim3((unsigned) q4g_qsa_pool_nt),
                  (size_t) (lds / 2), s, a);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

void q4g_qsa_select(q4g_stream_t s, const q4a_qsa_sel & a0, int max_pools, int ta) {
    const uint64_t lds = q4k_qsa_sel_check(a0, max_pools, ta);
    const unsigned gx  = (unsigned) (q4a_kpool_pad(max_pools) / 64);
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_qsa_sel a = a0;
        const int   n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0          = t0;
        {
#if defined(Q4_GPU_CUDA)
            const unsigned gx_cu = (unsigned) (q4a_kpool_pad(max_pools) / 16);
            auto *         k     = &q4k_qsa_score_cu_entry<q4g_qsa_score_nt>;
            Q4_LAUNCH(k, dim3(gx_cu, (unsigned) n, 1u), dim3((unsigned) q4g_qsa_score_nt),
                      (size_t) lds, s, a);
#else
            auto * k = &q4k_qsa_score_entry<q4g_qsa_score_nt>;
            Q4_LAUNCH(k, dim3(gx, (unsigned) n, 1u), dim3((unsigned) q4g_qsa_score_nt),
                      (size_t) lds, s, a);
#endif
            Q4G_CHECK(Q4G(GetLastError)());
        }
        {
            auto * k = &q4k_qsa_topk_entry<q4g_qsa_topk_nt>;
            Q4_LAUNCH(k, dim3((unsigned) n, 1u, 1u), dim3((unsigned) q4g_qsa_topk_nt),
                      (size_t) q4k_topk_lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

bool q4g_qsa_tc_supported(const q4a_qsa_sel & a) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (a.idim < 16 || a.idim > 128 || a.idim % 16 != 0 || a.ih <= 0 || a.seq.T_cap <= 8) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16) {
        return false;
    }
    static int ok = -1;
    if (ok < 0) {
        ok      = 0;
        int dev = 0;
        if (Q4G(GetDevice)(&dev) == Q4G(Success)) {
            int major = 0;
            if (Q4G(DeviceGetAttribute)(&major, Q4G(DevAttrComputeCapabilityMajor), dev) == Q4G(Success) &&
                major >= 8) {
                Q4G(FuncAttributes) f{};
                if (Q4G(FuncGetAttributes)(&f, (const void *) &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, true>) ==
                        Q4G(Success) &&
                    f.binaryVersion >= 80) {
                    ok = 1;
                }
            }
        }
    }
    return ok == 1;
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (a.idim < 16 || a.idim > 128 || a.idim % 16 != 0 || a.ih <= 0 || a.seq.T_cap <= 8) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16) {
        return false;
    }
    static int ok = -1;
    if (ok < 0) {
        ok      = 0;
        int dev = 0;
        q4g_device_prop_t p{};
        if (Q4G(GetDevice)(&dev) == Q4G(Success) && Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) &&
            q4k_wmma_amd_arch(p.gcnArchName)) {
            ok = 1;
        }
    }
    return ok == 1;
#else
    (void) a;
    return false;
#endif
}

void q4g_qsa_select_pf(q4g_stream_t s, const q4a_qsa_sel & a0, int max_pools, float * score_buf, int ta_buf) {
    (void) q4k_qsa_sel_check(a0, max_pools, q4a_attn_ta);
    const unsigned gx = (unsigned) (q4a_kpool_pad(max_pools) / Q4_QSA_TC_BN);
    const int      ta_raw = score_buf != nullptr && ta_buf >= q4a_attn_ta ? ta_buf : q4a_attn_ta;
    const int      ta     = ta_raw & ~(Q4_QSA_TC_BM - 1);
    float * const  sb     = score_buf != nullptr && ta_buf >= q4a_attn_ta ? score_buf : a0.score;
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_qsa_sel a = a0;
        const int   n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0          = t0;
        a.score       = sb;
        {
            const unsigned gy   = (unsigned) ((n + Q4_QSA_TC_BM - 1) / Q4_QSA_TC_BM);
            const bool     k_q8 = a.kv.kv_type == q4a_kv_q8_0;
            auto *         k    = k_q8 ? &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, true>
                                       : &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>;
            const size_t   lds  = k_q8 ? q4k_qsa_score_tc_lds<true, true>() : q4k_qsa_score_tc_lds<true, false>();
            Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4g_qsa_score_nt), lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
        {
            auto * k = &q4k_qsa_topk_fast_entry<q4g_qsa_topk_fast_nt>;
            Q4_LAUNCH(k, dim3((unsigned) n, 1u, 1u), dim3((unsigned) q4g_qsa_topk_fast_nt),
                      q4k_qsa_topk_fast_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
    }
}

void q4g_qsa_check() {
    q4g_check_kernel(&q4k_qsa_pool_entry<q4g_qsa_pool_nt>, q4g_qsa_pool_nt, "q4k_qsa_pool<64>");
    q4g_check_kernel(&q4k_qsa_tail_entry<q4g_qsa_pool_nt>, q4g_qsa_pool_nt, "q4k_qsa_tail<64>");
    q4g_check_kernel(&q4k_qsa_score_entry<q4g_qsa_score_nt>, q4g_qsa_score_nt, "q4k_qsa_score<256>");
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_qsa_score_cu_entry<q4g_qsa_score_nt>, q4g_qsa_score_nt, "q4k_qsa_score_cu<256>");
#endif
    q4g_check_kernel(&q4k_qsa_topk_entry<q4g_qsa_topk_nt>, q4g_qsa_topk_nt, "q4k_qsa_topk<512>");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, true>, q4g_qsa_score_nt,
                     "q4k_qsa_score_tc<256, true, true>");
    q4g_check_kernel(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>, q4g_qsa_score_nt,
                     "q4k_qsa_score_tc<256, true, false>");
    q4g_check_kernel(&q4k_qsa_topk_fast_entry<q4g_qsa_topk_fast_nt>, q4g_qsa_topk_fast_nt, "q4k_qsa_topk_fast<256>");
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int dev = 0;
    q4g_device_prop_t p{};
    if (Q4G(GetDevice)(&dev) == Q4G(Success) && Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) &&
        q4k_wmma_amd_arch(p.gcnArchName)) {
        q4g_check_kernel(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, true>, q4g_qsa_score_nt,
                         "q4k_qsa_score_tc<256, true, true>");
        q4g_check_kernel(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>, q4g_qsa_score_nt,
                         "q4k_qsa_score_tc<256, true, false>");
        q4g_check_kernel(&q4k_qsa_topk_fast_entry<q4g_qsa_topk_fast_nt>, q4g_qsa_topk_fast_nt,
                         "q4k_qsa_topk_fast<256>");
    }
#endif
}
