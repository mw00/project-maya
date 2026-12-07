// Project Maya - qwen4moe
//
// gpu/q4g_attn_pf.cu - CUDA entry points and launchers for tiled causal WMMA prompt Flash Attention (gpu/q4k_attn_pf.h).

#include "q4k_attn_pf.h"

namespace {

template <int NT, bool Q_SPLIT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_pf_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_pf<NT, Q_SPLIT>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_attn_pf_bq16_entry(const q4a_attn a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_attn_pf_bq16<NT>(q4_item(), lds, a);
}

bool q4g_attn_pf_bq16_ok() {
    static int ok = -1;
    if (ok < 0) {
        ok      = 0;
        int dev = 0;
        if (Q4G(GetDevice)(&dev) == Q4G(Success)) {
            int major = 0, max_smem = 0;
            if (Q4G(DeviceGetAttribute)(&major, Q4G(DevAttrComputeCapabilityMajor), dev) == Q4G(Success) &&
                major >= 8 &&
                Q4G(DeviceGetAttribute)(&max_smem, Q4G(DevAttrMaxSharedMemoryPerBlockOptin), dev) == Q4G(Success) &&
                max_smem >= (int) q4k_attn_pf_bq16_lds()) {
                Q4G(FuncAttributes) f{};
                if (Q4G(FuncGetAttributes)(&f, (const void *) &q4k_attn_pf_bq16_entry<Q4_ATTNPF_NT16>) ==
                        Q4G(Success) &&
                    f.binaryVersion >= 80) {
                    ok = 1;
                }
            }
        }
    }
    return ok == 1;
}
#endif

}  // namespace

bool q4g_attn_pf_supported(const q4a_attn & a) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (a.kv.hd != Q4_ATTNPF_HD || a.kv.nkv <= 0 || a.nh != a.kv.nkv * Q4_ATTNPF_GRP || a.seq.T_cap < 16) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16 && a.kv.kv_type != q4a_kv_f32) {
        return false;
    }
    static int ok = -1;
    if (ok < 0) {
        ok      = 0;
        int dev = 0;
        if (Q4G(GetDevice)(&dev) == Q4G(Success)) {
            int major = 0;
            if (Q4G(DeviceGetAttribute)(&major, Q4G(DevAttrComputeCapabilityMajor), dev) == Q4G(Success) &&
                major >= 7) {
                Q4G(FuncAttributes) f{};
                if (Q4G(FuncGetAttributes)(&f, (const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false>) ==
                        Q4G(Success) &&
                    f.binaryVersion >= 70) {
                    ok = 1;
                }
            }
        }
    }
    return ok == 1;
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (a.kv.hd != Q4_ATTNPF_HD || a.kv.nkv <= 0 || a.nh != a.kv.nkv * Q4_ATTNPF_GRP || a.seq.T_cap < 16) {
        return false;
    }
    if (a.kv.kv_type != q4a_kv_q8_0 && a.kv.kv_type != q4a_kv_f16 && a.kv.kv_type != q4a_kv_f32) {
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

void q4g_attn_pf(q4g_stream_t s, const q4a_attn & a) {
    (void) q4k_attn_args_check(a, 1);
    const unsigned n_qblk = (unsigned) ((a.seq.T_cap + Q4_ATTNPF_BQ - 1) / Q4_ATTNPF_BQ);
    if (a.kv.kv_type == q4a_kv_f32) {
        auto * k = &q4k_attn_pf_entry<Q4_ATTNPF_NT, true>;
        Q4_LAUNCH(k, dim3(n_qblk, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT),
                  q4k_attn_pf_lds<true>(), s, a);
    } else {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const bool kp_ok = a.kp == 0 || (a.kp > 0 && a.kp <= Q4_ATTNPF_BK && (Q4_ATTNPF_BK % a.kp == 0));
        if (kp_ok && a.seq.T_cap >= 128 && q4g_attn_pf_bq16_ok()) {
            const unsigned n_qblk16 = (unsigned) ((a.seq.T_cap + Q4_ATTNPF_BQ16 - 1) / Q4_ATTNPF_BQ16);
            auto *         k        = &q4k_attn_pf_bq16_entry<Q4_ATTNPF_NT16>;
            Q4_LAUNCH(k, dim3(n_qblk16, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT16),
                      q4k_attn_pf_bq16_lds(), s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        auto * k = &q4k_attn_pf_entry<Q4_ATTNPF_NT, false>;
        Q4_LAUNCH(k, dim3(n_qblk, (unsigned) a.kv.nkv, 1u), dim3((unsigned) Q4_ATTNPF_NT),
                  q4k_attn_pf_lds<false>(), s, a);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_attn_pf_check() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, true>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_lds<true>());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, true>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_lds<false>());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_entry<Q4_ATTNPF_NT, false>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_bq16_entry<Q4_ATTNPF_NT16>,
                                 Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) q4k_attn_pf_bq16_lds());
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_attn_pf_bq16_entry<Q4_ATTNPF_NT16>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, true>, Q4_ATTNPF_NT, "q4k_attn_pf<256, true>");
    q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false>");
    if (q4g_attn_pf_bq16_ok()) {
        q4g_check_kernel(&q4k_attn_pf_bq16_entry<Q4_ATTNPF_NT16>, Q4_ATTNPF_NT16, "q4k_attn_pf_bq16<256>");
    }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int dev = 0;
    q4g_device_prop_t p{};
    if (Q4G(GetDevice)(&dev) == Q4G(Success) && Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success) &&
        q4k_wmma_amd_arch(p.gcnArchName)) {
        q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, true>, Q4_ATTNPF_NT, "q4k_attn_pf<256, true>");
        q4g_check_kernel(&q4k_attn_pf_entry<Q4_ATTNPF_NT, false>, Q4_ATTNPF_NT, "q4k_attn_pf<256, false>");
    }
#endif
}
