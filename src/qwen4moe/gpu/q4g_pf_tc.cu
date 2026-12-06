// Project Maya - qwen4moe
//
// gpu/q4g_pf_tc.cu - CUDA entry points and launchers for grouped MoE Tensor Core WMMA GEMM (gpu/q4k_pf_tc.h).

#include "q4k_pf_tc.h"
#include "q4k_pfil.h"

#include <string>

namespace {

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_x_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_x_to_f16<NT, false>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_pftc_wmma_entry(const q4a_pf_tc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_pf_tc_wmma<NT, TYPE>(q4_item(), lds, a);
}

}  // namespace

bool q4g_pf_tc_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        return false;
    }
    int major = 0;
    if (Q4G(DeviceGetAttribute)(&major, Q4G(DevAttrComputeCapabilityMajor), dev) != Q4G(Success)) {
        return false;
    }
    if (major < 7) {
        return false;
    }
    Q4G(FuncAttributes) f{};
    if (Q4G(FuncGetAttributes)(&f, (const void *) &q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ1_S>) != Q4G(Success)) {
        return false;
    }
    return f.binaryVersion >= 70;
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    int dev = 0;
    q4g_device_prop_t p{};
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || Q4G(GetDeviceProperties)(&p, dev) != Q4G(Success)) {
        return false;
    }
    return q4k_wmma_amd_arch(p.gcnArchName);
#else
    return false;
#endif
}

void q4g_pf_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b) {
    q4a_check_pf_gemm(a, "gemm_pf_tc");
    if (a.w.n_out <= 0) {
        return;
    }
    const int32_t ldk = (a.w.n_in + 31) & ~31;
    // Stage 1: pre-convert X[a.T, n_in] -> X_f16[a.T, ldk] + inv_cs[a.T] ONCE
    {
        q4a_tc_x xa{};
        xa.x      = a.x;
        xa.ldx    = a.ldx;
        xa.n_in   = a.w.n_in;
        xa.ldk    = ldk;
        xa.T      = a.T;
        xa.x16    = b.x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = b.inv_cs;
        auto * kx = &q4k_pftc_x_entry<Q4_TC_NT>;
        Q4_LAUNCH(kx, dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) Q4_TC_NT), 16 * sizeof(float), s, xa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    // Stage 2: grouped MoE WMMA
    q4a_pf_tc pa{};
    pa.mm     = a;
    pa.x16    = b.x16;
    pa.inv_cs = b.inv_cs;
    pa.ldk    = ldk;
    pa.is_f8  = (a.w.type == q4::T_F8_E4M3) ? 1 : 0;

    void (*k)(const q4a_pf_tc) = nullptr;
    switch (a.w.type) {
#define Q4_CASE(T)                                            \
    case q4::T_##T:                                           \
        k = &q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_##T>;      \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        default:
            throw q4::error("q4g_pf_tc: no decoder for type " + std::to_string(a.w.type));
    }
    const dim3 grid((unsigned) ((a.w.n_out + Q4_PFTC_BM - 1) / Q4_PFTC_BM), (unsigned) a.n_tiles, 1u);
    Q4_LAUNCH(k, grid, dim3((unsigned) Q4_PFTC_NT), q4k_pf_tc_lds(), s, pa);
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_pf_tc_check() {
    q4g_check_kernel(&q4k_pftc_x_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_pftc_x_to_f16<256>");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ1_S>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ2_XXS>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ1_S>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ1_S>");
    q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ2_XXS>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ2_XXS>");
    q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_Q4_K>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, Q4_K>");
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (q4g_pf_tc_supported()) {
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ1_S>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ1_S>");
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_IQ2_XXS>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, IQ2_XXS>");
        q4g_check_kernel(&q4k_pftc_wmma_entry<Q4_PFTC_NT, q4::T_Q4_K>, Q4_PFTC_NT, "q4k_pf_tc_wmma<256, Q4_K>");
    }
#endif
}
