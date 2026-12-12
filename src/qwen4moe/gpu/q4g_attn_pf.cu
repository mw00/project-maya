// Project Maya - qwen4moe
//
// gpu/q4g_attn_pf.cu - CUDA entry points and launchers for tiled causal WMMA prompt Flash Attention (gpu/q4k_attn_pf.h).

#include "q4g_p4.h"
#include "q4k_attn_pf.h"

namespace {

template <int NT, bool Q_SPLIT, bool FAST_P = false>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_pf_entry(const q4a_attn a, bool skip_dense) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    if (skip_dense && q4k_attnpf_fa2_dense(a, q4_item().bx() * Q4_ATTNPF_BQ)) {
        return;
    }
    q4k_attn_pf<NT, Q_SPLIT, FAST_P>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
__global__ void Q4_LAUNCH_BOUNDS(Q4_ATTNPF_NT, 1) q4k_attn_pf_fa2_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_pf_fa2(q4_item(), lds, a);
}

// Set at context creation, before any graph capture. An opt-in failure leaves
// the standard tiled kernel available even if the device advertises enough LDS.
std::atomic<bool> fa2_ready[64] = {};

bool q4g_attn_pf_fa2_ok(const q4a_attn & a) {
    if (a.kv.kv_type == q4a_kv_f32 || a.seq.T_cap < 64) {
        return false;
    }
    if (a.kp != 0 && (a.kp > Q4_ATTNPF_BK || (Q4_ATTNPF_BK % a.kp) != 0)) {
        return false;
    }
    int dev = 0;
    return Q4G(GetDevice)(&dev) == Q4G(Success) && dev >= 0 && dev < 64 &&
           fa2_ready[dev].load(std::memory_order_acquire);
}
#endif

}  // namespace

bool q4g_attn_pf_supported(const q4a_attn & a, bool kernels2) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (a.kv.hd != Q4_ATTNPF_HD || a.kv.nkv <= 0 || a.nh != a.kv.nkv * Q4_ATTNPF_GRP || a.seq.T_cap < 16) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16 && a.kv.kv_type != q4a_kv_f32) {
        return false;
    }
    static q4g_cuda_cap_cache c_f32;
    static q4g_cuda_cap_cache c_other;
    static q4g_cuda_cap_cache c_fast;
    if (q4g_p4_compiled() && q4g_p4_cur_dev()) {
        return true;
    }
    if (a.kv.kv_type == q4a_kv_f32) {
        return c_f32.query(&q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>, 70, q4k_attn_pf_lds<true, false>());
    }
    if (kernels2) {
        return c_fast.query(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>, 70, q4k_attn_pf_lds<false, true>());
    }
    return c_other.query(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>, 70, q4k_attn_pf_lds<false, false>());
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    (void) kernels2;
    if (a.kv.hd != Q4_ATTNPF_HD || a.kv.nkv <= 0 || a.nh != a.kv.nkv * Q4_ATTNPF_GRP || a.seq.T_cap < 16) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16 && a.kv.kv_type != q4a_kv_f32) {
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

void q4g_attn_pf(q4g_stream_t s, const q4a_attn & a, bool kernels2) {
    (void) q4k_attn_args_check(a, 1);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (q4g_p4_compiled() && q4g_p4_cur_dev() && q4g_p4_attn_pf(s, a)) {
        return;
    }
#endif
    const unsigned n_qblk = (unsigned) ((a.seq.T_cap + Q4_ATTNPF_BQ - 1) / Q4_ATTNPF_BQ);
    if (a.kv.kv_type == q4a_kv_f32) {
        auto *       k   = &q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>;
        const size_t lds = q4k_attn_pf_lds<true, false>();
        Q4_LAUNCH(k, dim3(n_qblk, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT), lds, s, a, false);
    } else if (kernels2) {
        bool skip_dense = false;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (q4g_attn_pf_fa2_ok(a)) {
            const unsigned n_qblk_fa2 = (unsigned) ((a.seq.T_cap + Q4_ATTNPF_FA2_BQ - 1) / Q4_ATTNPF_FA2_BQ);
            const size_t   lds        = q4k_attn_pf_fa2_lds();
            Q4_LAUNCH(q4k_attn_pf_fa2_entry, dim3(n_qblk_fa2, (unsigned) a.kv.nkv, 1u),
                      dim3((unsigned) Q4_ATTNPF_NT), lds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            if (a.kp == 0) {
                return;
            }
            // QSA can cross the dense/sparse boundary within a step. Both
            // launches use the live step on device, including on graph replay.
            skip_dense = true;
        }
#endif
        auto *       k   = &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>;
        const size_t lds = q4k_attn_pf_lds<false, true>();
        Q4_LAUNCH(k, dim3(n_qblk, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT), lds, s, a, skip_dense);
    } else {
        auto *       k   = &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>;
        const size_t lds = q4k_attn_pf_lds<false, false>();
        Q4_LAUNCH(k, dim3(n_qblk, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT), lds, s, a, false);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_attn_pf_check() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_lds<true, false>());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_lds<false, false>());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_lds<false, true>());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    int dev = 0;
    if (Q4G(GetDevice)(&dev) == Q4G(Success) && dev >= 0 && dev < 64 &&
        q4g_cuda_kernel_capable_dev(dev, &q4k_attn_pf_fa2_entry, 80, q4k_attn_pf_fa2_lds())) {
        const auto rc = Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_fa2_entry,
                                              Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_fa2_lds());
        if (rc == Q4G(Success)) {
            q4g_check_kernel(&q4k_attn_pf_fa2_entry, Q4_ATTNPF_NT, "q4k_attn_pf_fa2");
            (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_fa2_entry,
                                         Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
            fa2_ready[dev].store(true, std::memory_order_release);
        } else {
            (void) Q4G(GetLastError)();
        }
    }
    q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, true, false>");
    q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false, false>");
    q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false, true>");
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int dev = 0;
    q4g_device_prop_t p{};
    if (Q4G(GetDevice)(&dev) == Q4G(Success) && Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) &&
        q4k_wmma_amd_arch(p.gcnArchName)) {
        q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, true, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, true, false>");
        q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false, false>");
        q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false, true>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false, true>");
    }
#endif
}
