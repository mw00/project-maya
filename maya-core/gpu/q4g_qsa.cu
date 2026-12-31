// Project Maya - Maya-Core
//
// q4g_qsa.cu - the CUDA / HIP / emulation entry points and launchers of the QSA indexer kernels (gpu/q4k_qsa.h,
// docs/maya-core/GPU_DESIGN.md 4.8.3, 4.8.5, 4.8.6). The SYCL twin is sycl/q4s_qsa.cpp.
//
//   q4g_qsa_pool(s, a, pools_cap)          q4k_qsa_pool<64> on (ceil(pools_cap/4)) when pools_cap > 0, then
//                                          q4k_qsa_tail<64> on (ceil(T_cap/4))
//   q4g_qsa_select(s, a, max_pools, ta)    per sub-batch of ta <= 32 tokens: q4k_qsa_score<256> on
//                                          (kpool_pad(max_pools)/64, n), then q4k_qsa_topk<512> on (n)
//   q4g_qsa_select_pf(s, a, max_pools, ...) Ampere sm_80+ Tensor-Core score + fast 256-thread top-k
//   q4g_qsa_check()                        at context creation (rule R4)

#include "q4g_p4.h"
#include "q4k_qsa.h"
#include "q4k_qsa_p4.h"
#include "q4k_sm75_tc_check.h"
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include "q4g_ctx.h"
#endif

#include <atomic>
#include <cstdio>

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

template <int NT> __global__ void Q4_CUDA_LB(NT, 1) q4k_qsa_topk_entry(const q4a_qsa_sel a) {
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
#if defined(Q4_GPU_CUDA)
    const unsigned gx = (unsigned) (q4a_kpool_pad(max_pools) / 16);
#else
    const unsigned gx = (unsigned) (q4a_kpool_pad(max_pools) / 64);
#endif
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_qsa_sel a = a0;
        const int   n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0          = t0;
        {
#if defined(Q4_GPU_CUDA)
            auto * k = &q4k_qsa_score_cu_entry<q4g_qsa_score_nt>;
#else
            auto * k = &q4k_qsa_score_entry<q4g_qsa_score_nt>;
#endif
            Q4_LAUNCH(k, dim3(gx, (unsigned) n, 1u), dim3((unsigned) q4g_qsa_score_nt),
                      (size_t) lds, s, a);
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

bool q4g_qsa_tc_supported(const q4a_qsa_sel & a, bool kernels2) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (a.ih <= 0 || a.seq.T_cap <= 8) {
        return false;
    }
    if (a.idim < 32 || a.idim > 128 || a.idim % 32 != 0) {
        static std::atomic<bool> logged{false};
        if (a.idim > 0 && !logged.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[qsa] indexer head_dim=%d is not a multiple of 32 in [32, 128]; using general QSA score path\n",
                         a.idim);
        }
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16) {
        return false;
    }
    if (q4g_p4_compiled() && q4g_p4_cur_dev() && a.idim == 128) {
        return true;
    }
    static q4g_cuda_cap_cache c_q8;
    static q4g_cuda_cap_cache c_f16;
    const bool                k_q8 = a.kv.kv_type == q4a_kv_q8_0;
    const size_t              lds  = k_q8 ? q4k_qsa_score_tc_lds<false, true>() : q4k_qsa_score_tc_lds<true, false>();
    const uint64_t            gen  = q4g_peer_context_generation();
    if (k_q8 ? c_q8.query(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, false, true>, 80, lds, gen)
             : c_f16.query(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>, 80, lds, gen)) {
        return true;
    }
    if (!kernels2) {
        return false;
    }
    // Probed HMMA.884 ([70, 75)) or self-checked HMMA.1688 ([75, 80)) paths (gated behind MAYA_Q4_GPU_KERNELS2).
    static std::atomic<int8_t> h884_q8[64]   = {};
    static std::atomic<int8_t> h884_f16[64]  = {};
    static std::atomic<int8_t> h1688_q8[64]  = {};
    static std::atomic<int8_t> h1688_f16[64] = {};
    int                        dev           = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) {
        return false;
    }
    const q4g_device_info di = q4g_query_device(dev);
    const void *          fn = k_q8 ? (const void *) &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, false, true>
                                    : (const void *) &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>;
    if (di.caps.has_hmma884) {
        std::atomic<int8_t> * const cache = k_q8 ? h884_q8 : h884_f16;
        if (dev < 64) {
            const int8_t s = cache[dev].load(std::memory_order_acquire);
            if (s != 0) {
                return s == 2;
            }
        }
        const bool ok = q4g_cuda_kernel_capable_range_dev(dev, fn, 70, 75, lds);
        if (dev < 64) {
            cache[dev].store(ok ? 2 : 1, std::memory_order_release);
        }
        return ok;
    }
    if (di.caps.has_hmma1688) {
        if (!q4k_sm75_chk::ready_cur()) {
            return false;
        }
        std::atomic<int8_t> * const cache = k_q8 ? h1688_q8 : h1688_f16;
        if (dev < 64) {
            const int8_t s = cache[dev].load(std::memory_order_acquire);
            if (s != 0) {
                return s == 2;
            }
        }
        const bool ok = q4g_cuda_kernel_capable_range_dev(dev, fn, 75, 80, lds);
        if (dev < 64) {
            cache[dev].store(ok ? 2 : 1, std::memory_order_release);
        }
        return ok;
    }
    return false;
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    (void) kernels2;
    if (a.idim < 32 || a.idim > 128 || a.idim % 32 != 0 || a.ih <= 0 || a.seq.T_cap <= 8) {
        if (a.idim > 0 && a.seq.T_cap > 8 && (a.idim < 32 || a.idim > 128 || a.idim % 32 != 0)) {
            static bool noted = false;
            if (!noted) {
                noted = true;
                fprintf(stderr, "q4g_qsa_tc_supported: idim=%d requires a multiple of 32 in [32, 128]; using general QSA scorer\n",
                        a.idim);
            }
        }
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16) {
        return false;
    }
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        return false;
    }
    static int8_t cache[64] = {};
    if (dev >= 0 && dev < 64 && cache[dev] != 0) {
        return cache[dev] == 2;
    }
    q4g_device_prop_t p{};
    const bool        ok = Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) && q4k_wmma_amd_arch(p.gcnArchName);
    if (dev >= 0 && dev < 64) {
        cache[dev] = ok ? 2 : 1;
    }
    return ok;
#else
    (void) a;
    (void) kernels2;
    return false;
#endif
}

void q4g_qsa_select_pf(q4g_stream_t s, const q4a_qsa_sel & a0, int max_pools, float * score_buf, int ta_buf) {
    (void) q4k_qsa_sel_check(a0, max_pools, q4a_attn_ta);
    if (a0.idim < 32 || a0.idim > 128 || a0.idim % 32 != 0) {
        throw q4::error("qsa_select_pf: TC score kernel requires idim in {32, 64, 96, 128}, got " +
                        std::to_string(a0.idim));
    }
    if (a0.kv.kv_type != q4a_kv_q8_0 && a0.kv.kv_type != q4a_kv_f16) {
        throw q4::error("qsa_select_pf: TC score kernel requires Q8_0 or F16 KV");
    }
    const unsigned gx = (unsigned) (q4a_kpool_pad(max_pools) / Q4_QSA_TC_BN);
    const int      ta_raw = score_buf != nullptr && ta_buf >= q4a_attn_ta ? ta_buf : q4a_attn_ta;
    const int      ta     = ta_raw & ~(Q4_QSA_TC_BM - 1);
    float * const  sb     = score_buf != nullptr && ta_buf >= q4a_attn_ta ? score_buf : a0.score;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (q4g_p4_compiled() && q4g_p4_cur_dev() && a0.idim == 128) {
        const unsigned gx_p4 = (unsigned) (q4a_kpool_pad(max_pools) / q4k_qsa_p4_bn);
        for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
            q4a_qsa_sel a = a0;
            const int   n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
            a.t0          = t0;
            a.score       = sb;
            const unsigned gy_p4 = (unsigned) ((n + q4k_qsa_p4_bm - 1) / q4k_qsa_p4_bm);
            (void) q4g_p4_qsa_score(s, a, gx_p4, gy_p4);
            Q4_LAUNCH(q4k_qsa_topk_fast_entry<q4g_qsa_topk_fast_nt>, dim3((unsigned) n, 1u, 1u),
                      dim3((unsigned) q4g_qsa_topk_fast_nt), q4k_qsa_topk_fast_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
        }
        return;
    }
#endif
    for (int t0 = 0; t0 < a0.seq.T_cap; t0 += ta) {
        q4a_qsa_sel a = a0;
        const int   n = a0.seq.T_cap - t0 < ta ? a0.seq.T_cap - t0 : ta;
        a.t0          = t0;
        a.score       = sb;
        {
            const unsigned gy   = (unsigned) ((n + Q4_QSA_TC_BM - 1) / Q4_QSA_TC_BM);
            const bool     k_q8 = a.kv.kv_type == q4a_kv_q8_0;
            auto *         k    = k_q8 ? &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, false, true>
                                       : &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>;
            const size_t   lds  = k_q8 ? q4k_qsa_score_tc_lds<false, true>() : q4k_qsa_score_tc_lds<true, false>();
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
    q4g_check_kernel(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, false, true>, q4g_qsa_score_nt,
                     "q4k_qsa_score_tc<256, false, true>");
    q4g_check_kernel(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>, q4g_qsa_score_nt,
                     "q4k_qsa_score_tc<256, true, false>");
    q4g_check_kernel(&q4k_qsa_topk_fast_entry<q4g_qsa_topk_fast_nt>, q4g_qsa_topk_fast_nt, "q4k_qsa_topk_fast<256>");
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int dev = 0;
    q4g_device_prop_t p{};
    if (Q4G(GetDevice)(&dev) == Q4G(Success) && Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) &&
        q4k_wmma_amd_arch(p.gcnArchName)) {
        q4g_check_kernel(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, false, true>, q4g_qsa_score_nt,
                         "q4k_qsa_score_tc<256, false, true>");
        q4g_check_kernel(&q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>, q4g_qsa_score_nt,
                         "q4k_qsa_score_tc<256, true, false>");
        q4g_check_kernel(&q4k_qsa_topk_fast_entry<q4g_qsa_topk_fast_nt>, q4g_qsa_topk_fast_nt,
                         "q4k_qsa_topk_fast<256>");
    }
#endif
}

bool q4g_qsa_tc_hmma1688_hw_ok() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) {
        return false;
    }
    const q4g_device_info di = q4g_query_device(dev);
    return di.caps.has_hmma1688 &&
           q4g_cuda_kernel_capable_range_dev(dev, &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>, 75, 80,
                                             q4k_qsa_score_tc_lds<true, false>()) &&
           q4g_cuda_kernel_capable_range_dev(dev, &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, false, true>, 75, 80,
                                             q4k_qsa_score_tc_lds<false, true>());
#else
    return true;
#endif
}

bool q4g_qsa_score_ref_selfcheck_launch(q4g_stream_t s, const q4a_qsa_sel & a, int max_pools) {
    const uint64_t lds = q4k_qsa_sel_check(a, max_pools, q4a_attn_ta);
    const unsigned gx  = (unsigned) (q4a_kpool_pad(max_pools) / 64);
    auto *         k   = &q4k_qsa_score_entry<q4g_qsa_score_nt>;
    Q4_LAUNCH(k, dim3(gx, (unsigned) a.seq.T_cap, 1u), dim3((unsigned) q4g_qsa_score_nt), (size_t) lds, s, a);
    return Q4G(GetLastError)() == Q4G(Success);
}

bool q4g_qsa_score_tc_selfcheck_launch(q4g_stream_t s, const q4a_qsa_sel & a, int max_pools) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const unsigned gx   = (unsigned) (q4a_kpool_pad(max_pools) / Q4_QSA_TC_BN);
    const unsigned gy   = (unsigned) ((a.seq.T_cap + Q4_QSA_TC_BM - 1) / Q4_QSA_TC_BM);
    const bool     k_q8 = a.kv.kv_type == q4a_kv_q8_0;
    auto *         k    = k_q8 ? &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, false, true>
                               : &q4k_qsa_score_tc_entry<q4g_qsa_score_nt, true, false>;
    const size_t   lds  = k_q8 ? q4k_qsa_score_tc_lds<false, true>() : q4k_qsa_score_tc_lds<true, false>();
    Q4_LAUNCH(k, dim3(gx, gy, 1u), dim3((unsigned) q4g_qsa_score_nt), lds, s, a);
    return Q4G(GetLastError)() == Q4G(Success);
#else
    return q4g_qsa_score_ref_selfcheck_launch(s, a, max_pools);
#endif
}
