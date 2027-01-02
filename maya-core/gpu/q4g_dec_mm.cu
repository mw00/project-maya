// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/backend-table.md
// Project Maya - Maya-Core
//
// gpu/q4g_dec_mm.cu - CUDA / HIP / emulation entry points and launchers for coalesced T = 1..8 exact FP32 dense
// decode GEMVs (F32, BF16, Q5_K, Q8_0) and fused Q5_K shared-expert gate+up+SwiGLU (gpu/q4k_dec_mm.h).
//
#include "q4g_p4.h"
#include "q4k_dec_mm.h"
#include "q4k_i8g128_imma.h"
#include "q4k_i8g128_imma_check.h"
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include "q4g_ctx.h"
#endif

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

template <int G32, int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_f32_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_f32<G32, TC>(q4_item(), lds, a, 0);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_f32_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_f32_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int G32, int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_bf16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16<G32, TC>(q4_item(), lds, a, 0);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_bf16_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_bf16_v2_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16_v2<NT, G32, TC>(q4_item(), lds, a, 0);
}

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_bf16_v2_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1, int s2) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16_v2_multi<NT, G32, TC>(q4_item(), lds, a, b, c, d, s0, s1, s2);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_bf16_v2_swiglu_entry(const q4a_mm a, const float * shgu, int32_t ld_shgu) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_bf16_v2_swiglu<NT, TC>(q4_item(), lds, a, shgu, ld_shgu);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_quant_i8g128_entry(const float * x, int32_t ldx, int32_t T, int32_t n_in, uint8_t * y, uint64_t row_bytes) {
    q4k_quant_i8g128<NT>(q4_item(), x, ldx, T, n_in, y, row_bytes);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_i8g128_entry(const q4a_mm a, const uint8_t * xq, uint64_t xq_rb) {
    q4k_dec_i8g128<NT, TC>(q4_item(), a, xq, xq_rb, 0);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_i8g128_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, const uint8_t * xq,
                               uint64_t xq_rb, int s0, int s1, int s2) {
    q4k_dec_i8g128_multi<NT, TC>(q4_item(), a, b, c, d, xq, xq_rb, s0, s1, s2);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_i8g128_fused_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_fused<NT, TC>(q4_item(), lds, a, 0);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_i8g128_multi_fused_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1,
                                     int s2) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_multi_fused<NT, TC>(q4_item(), lds, a, b, c, d, s0, s1, s2);
}

template <int NT, int TC>
__global__ void Q4_CUDA_LB(NT, NT == 128 ? 4 : 2)
    q4k_dec_i8g128_swiglu_entry(const q4a_mm a, const float * shgu, int32_t ld_shgu) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_swiglu<NT, TC>(q4_item(), lds, a, shgu, ld_shgu);
}

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_i8g128_f32x_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_f32x<NT, G32, TC>(q4_item(), lds, a, 0);
}

template <int NT, int G32, int TC>
__global__ void Q4_CUDA_LB(NT, 2)
    q4k_dec_mixed_v2_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1, int s2) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_mixed_v2_multi<NT, G32, TC>(q4_item(), lds, a, b, c, d, s0, s1, s2);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(128) q4k_dec_q8_0_q8x_t16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q8_0_q8x_t16<TC>(q4_item(), lds, a);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_i8g128_swiglu_mr2_entry(const q4a_mm a, const float * shgu, int32_t ld_shgu) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_swiglu_mr2<NT, TC>(q4_item(), lds, a, shgu, ld_shgu);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(128)
    q4k_dec_i8g128_f32x_smem_sk_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0,
                                            int s1, int s2, float * sk_part, uint32_t * sk_done) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_f32x_smem_sk_multi<TC>(q4_item(), lds, a, b, c, d, s0, s1, s2, sk_part, sk_done);
}

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_mixed_v2_split_mr2_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0,
                                           int s1, int s2) {
    q4k_dec_mixed_v2_split_mr2_multi<NT, TC>(q4_item(), nullptr, a, b, c, d, s0, s1, s2);
}

template <int NT, int G32, int TC, bool HAS_BF16 = false>
__global__ void Q4_CUDA_LB(NT, 1)
    q4k_dec_i8g128_f32x_mr4_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1,
                                        int s2) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_f32x_mr4_multi<NT, G32, TC, HAS_BF16>(q4_item(), lds, a, b, c, d, s0, s1, s2);
}

template <int NT, int G32, int TC, bool HAS_BF16 = false, int MR = 2>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_i8g128_f32x_mr2_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1,
                                        int s2) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_f32x_mr2_multi<NT, G32, TC, HAS_BF16, MR>(q4_item(), lds, a, b, c, d, s0, s1, s2);
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
template <int NT, int G32, int TC, bool ALL_I8>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_mixed_v2_multi_hip_entry(const float * x, int32_t ldx, int32_t n_in, int32_t T, const q4a_dec_slot_hip s0m,
                                     const q4a_dec_slot_hip s1m, const q4a_dec_slot_hip s2m, const q4a_dec_slot_hip s3m,
                                     int s0, int s1, int s2) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_mixed_v2_multi_hip<NT, G32, TC, ALL_I8>(q4_item(), lds, x, ldx, n_in, T, s0m, s1m, s2m, s3m, s0, s1, s2);
}

template <int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q8_0_w1_hip_entry(const q4a_mm a) {
    q4k_dec_q8_0_w1_hip<TC>(q4_item(), a, 0);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_q8_0_w1_hip_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    q4k_dec_q8_0_w1_hip_multi<TC>(q4_item(), a, b, c, s0, s1);
}

template <int TC, int RPW>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q8_0_w1_hip_tiled_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q8_0_w1_hip_tiled<TC, RPW>(q4_item(), lds, a, 0);
}

template <int TC, int RPW>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_q8_0_w1_hip_tiled_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q8_0_w1_hip_tiled_multi<TC, RPW>(q4_item(), lds, a, b, c, s0, s1);
}

template <int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q8_0_smallk_hip_entry(const q4a_mm a) {
    q4k_dec_q8_0_smallk_hip<TC>(q4_item(), a);
}


template <int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q4_0_w1_hip_entry(const q4a_mm a) {
    q4k_dec_q4_0_w1_hip<TC>(q4_item(), a);
}

namespace {
struct q4g_dec_hip_caps_t {
    int  n_cu         = 0;
    int  warp_size    = 32;
    bool tiled_q8_ok  = false;
    bool is_gfx1151   = false;
};

q4g_dec_hip_caps_t q4g_dec_hip_caps() {
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        return {};
    }
    static q4g_dec_hip_caps_t cache[64] = {};
    if (cache[dev].n_cu > 0) {
        return cache[dev];
    }
    q4g_device_prop_t  p{};
    q4g_dec_hip_caps_t c{};
    if (Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success)) {
        c.n_cu      = p.multiProcessorCount > 0 ? p.multiProcessorCount : 40;
        c.warp_size = p.warpSize > 0 ? p.warpSize : 32;
        c.is_gfx1151 =
            std::strncmp(p.gcnArchName, "gfx1151", 7) == 0 ||
            std::strncmp(p.gcnArchName, "gfx1100", 7) == 0;
        c.tiled_q8_ok =
            std::strncmp(p.gcnArchName, "gfx11", 5) == 0 ||
            std::strncmp(p.gcnArchName, "gfx12", 5) == 0 ||
            std::strncmp(p.gcnArchName, "gfx90a", 6) == 0 ||
            std::strncmp(p.gcnArchName, "gfx94", 5) == 0 ||
            std::strncmp(p.gcnArchName, "gfx95", 5) == 0;
    } else {
        (void) Q4G(GetLastError)();
        c.n_cu = 40;
    }
    cache[dev] = c;
    return c;
}

bool q4g_dec_hip_is_gfx1151() {
    return q4g_dec_hip_caps().is_gfx1151;
}

inline int q4g_dec_hip_q8_rpw(int tot_out, int tc, int scale_cu, const q4g_dec_hip_caps_t & caps) {
    const int eff_cu  = (scale_cu > 0) ? scale_cu : caps.n_cu;
    const int ctas_r4 = (tot_out + 31) / 32;
    // At TC=8, RPW=2 uses <= 60 VGPRs (32 waves/CU on RDNA3) vs 81 VGPRs for RPW=4, so prefer RPW=2 unless
    // tot_out is very tall (>= 6 CTAs/CU). At TC<=4 both fit peak occupancy; use RPW=4 once >= 2-3 CTAs/CU.
    const int min_r4  = (tc >= 8) ? (eff_cu * (caps.warp_size >= 64 ? 4 : 6))
                      : (tc >= 4) ? (eff_cu * (caps.warp_size >= 64 ? 2 : 3))
                                  : (eff_cu * 2);
    return (ctas_r4 >= min_r4) ? 4 : 2;
}
}  // namespace

template <int NT, int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_i8g128_f32x_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, const q4a_mm d, int s0, int s1, int s2) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_f32x_multi<NT, G32, TC>(q4_item(), lds, a, b, c, d, s0, s1, s2);
}
#endif

template <int NT, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_i8g128_swiglu_f32_entry(const q4a_mm a, const float * shgu, int32_t ld_shgu) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_i8g128_swiglu_f32<NT, TC>(q4_item(), lds, a, shgu, ld_shgu);
}

#if Q4K_I8G128_IMMA_HOST_ENABLED
template <int BM, int BN, int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_i8g128_imma_gemm_entry(const q4a_i8g128_imma_gemm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_i8g128_imma_gemm<BM, BN, NT>(q4_item(), lds, a);
}

template <int NT, bool FAST_ACT = false>
__global__ void Q4_LAUNCH_BOUNDS(NT, 2) q4k_i8g128_imma_hc_mix4_entry(const q4a_i8g128_imma_hc_mix4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_i8g128_imma_hc_mix4<NT, FAST_ACT>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <bool HAS_M1, bool FAST_ACT = false>
__global__ void Q4_LAUNCH_BOUNDS(512, 1) q4k_i8g128_imma_dual_m256_entry(const q4a_i8g128_imma_dual a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_i8g128_imma_dual_m256<HAS_M1, FAST_ACT>(q4_item(), lds, a);
}

template <bool HAS_M1, bool FAST_ACT = false>
__global__ void Q4_LAUNCH_BOUNDS(256, 2) q4k_i8g128_imma_dual_m128_entry(const q4a_i8g128_imma_dual a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_i8g128_imma_dual_m128<HAS_M1, FAST_ACT>(q4_item(), lds, a);
}

template <bool FAST_ACT = true>
__global__ void Q4_LAUNCH_BOUNDS(512, 1)
    q4k_i8g128_imma_gu_swiglu_q_entry(const q4a_i8g128_imma_dual a, uint8_t * yq_out, uint64_t yq_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_i8g128_imma_gu_swiglu_q<FAST_ACT>(q4_item(), lds, a, yq_out, yq_rb);
}

__global__ void Q4_LAUNCH_BOUNDS(128, 4) q4k_i8g128_imma_dual_m32_entry(const q4a_i8g128_imma_dual a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_i8g128_imma_dual_m32(q4_item(), lds, a);
}
#endif
#endif

template <int G32, int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q8_0_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q8_0<G32, TC>(q4_item(), lds, a, 0);
}

#if defined(Q4_GPU_CUDA)
template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_shexp_gu_swiglu_q8_0_cu_entry(const q4a_mm gate, const q4a_mm up, float * y) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_shexp_gu_swiglu_q8_0_cu<TC>(q4_item(), lds, gate, up, y);
}
#endif

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_q8_0_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q8_0_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_shexp_gu_swiglu_q5k_entry(const q4a_mm gate, const q4a_mm up, float * y) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_shexp_gu_swiglu_q5k<G32, TC>(q4_item(), lds, gate, up, y);
}

template <int G32, int TC> __global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt) q4k_dec_q5k_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k<G32, TC>(q4_item(), lds, a, 0);
}

template <int G32, int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_dec_nt)
    q4k_dec_q5k_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int G32, int TC> __global__ void Q4_CUDA_LB(q4k_dec_nt, 2) q4k_dec_q4k_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q4k<G32, TC>(q4_item(), lds, a, 0);
}

template <int G32, int TC>
__global__ void Q4_CUDA_LB(q4k_dec_nt, 2)
    q4k_dec_q4k_multi_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q4k_multi<G32, TC>(q4_item(), lds, a, b, c, s0, s1);
}

#if defined(Q4_GPU_CUDA)
template <int NT, int G16, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_q4k_hw16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q4k_hw16<NT, G16, TC>(q4_item(), lds, a, 0);
}

template <int NT, int G16, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_q4k_multi_hw16_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q4k_multi_hw16<NT, G16, TC>(q4_item(), lds, a, b, c, s0, s1);
}

template <int NT, int G16, int TC> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_dec_q5k_hw16_entry(const q4a_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k_hw16<NT, G16, TC>(q4_item(), lds, a, 0);
}

template <int NT, int G16, int TC>
__global__ void Q4_LAUNCH_BOUNDS(NT)
    q4k_dec_q5k_multi_hw16_entry(const q4a_mm a, const q4a_mm b, const q4a_mm c, int s0, int s1) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_dec_q5k_multi_hw16<NT, G16, TC>(q4_item(), lds, a, b, c, s0, s1);
}
#endif

namespace {

// Unit-count-adaptive warp-group planners for decode GEMVs: return v1.2.6 cutoffs when scale_cu <= 80
// (including scale_cu == 0 when MAYA_Q4_GPU_SCALE=off), and target >= 2 * scale_cu CTAs on >80-unit GPUs.
// Independent of T so T = 1 and verify windows (T = 2..8) share identical lane-group reduction trees.
inline int q4g_dec_f32_g32(int n_out, int n_in, int scale_cu) {
    if (scale_cu > 80) {
        const int target = 2 * scale_cu;
        if ((n_out + 7) / 8 >= target) {
            return 1;
        }
        if ((n_out + 1) / 2 >= target || n_in < 4096) {
            return 4;
        }
        return 8;
    }
    (void) n_in;
#if defined(Q4_GPU_HIP)
    return n_out < 64 ? 8 : (n_out >= 2048 ? 1 : 4);
#else
    return n_out >= 2048 ? 1 : 4;
#endif
}

inline int q4g_dec_qk_g(int n_out, int nb, int scale_cu) {
    if (scale_cu > 80) {
#if defined(Q4_GPU_HIP)
        // HIP uses NT=256 (8 waves/WG) at g=1: 2 WGs/CU saturates the GPU.
        const int target = 2 * scale_cu;
#else
        // CUDA uses NT=64 (2 warps/WG) at g=1: require 4 WGs/SM (8 warps/SM) so N=2048 stays at g=4
        // monotonically across 80, 82, 108, 128, 132, 170 SMs.
        const int target = 4 * scale_cu;
#endif
        return (n_out + 7) / 8 >= target ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
    }
#if defined(Q4_GPU_HIP)
    return (n_out < 512 && nb >= 16) ? 4 : ((n_out < 1024 && nb >= 8) ? 2 : 1);
#else
    return n_out >= 4096 ? 1 : (nb >= 4 ? 4 : (nb >= 2 ? 2 : 1));
#endif
}

inline int q4g_shexp_g32(int n_out, int scale_cu) {
    if (scale_cu > 80) {
        return (n_out + 3) / 4 >= 2 * scale_cu ? 2 : 4;
    }
#if defined(Q4_GPU_HIP)
    return 2;
#else
    return 4;
#endif
}

// G32 of the rebuilt decode products: how many 32-lane sub-groups share one row. It fixes the per-row reduction
// order, so it is a function of the layer's shape alone - never of the unit count, cache size or T - ensuring every
// device and every batch size sums each row identically. Named shape classes (first match wins; 1 sub-group/row
// otherwise): a wide row in a narrow-output layer splits across more sub-groups so the layer fills its work-groups;
// a tall-output layer keeps 1 sub-group/row to minimise redundant activation reads.
struct q4g_dec_g32_class {
    int min_n_in;  // minimum input width (elements per row)
    int max_rows;  // maximum output rows
    int g32;       // 32-lane sub-groups assigned per output row
};

template <int N>
constexpr int q4g_dec_g32_pick(const q4g_dec_g32_class (&cls)[N], int n_in, int rows) {
    for (int i = 0; i < N; ++i) {
        if (n_in >= cls[i].min_n_in && rows <= cls[i].max_rows) {
            return cls[i].g32;
        }
    }
    return 1;
}

// BF16 decode shape classes (8 elements per lane per pass): wide-K narrow-N -> 8, medium-K medium-N -> 4, else 1.
constexpr q4g_dec_g32_class q4g_dec_bf16_v2_classes[] = {{4096, 512, 8}, {1024, 1536, 4}};
// 8-bit group-128 decode shape classes (16 elements per lane per pass, 2x BF16): fewer sub-groups per row at equal K.
constexpr q4g_dec_g32_class q4g_dec_i8g128_classes[] = {{4096, 320, 8}, {4096, 512, 4}, {2048, 768, 4}};

static_assert(q4g_dec_g32_pick(q4g_dec_bf16_v2_classes, 4096, 512) == 8 &&
                  q4g_dec_g32_pick(q4g_dec_bf16_v2_classes, 4096, 513) == 4 &&
                  q4g_dec_g32_pick(q4g_dec_bf16_v2_classes, 1024, 1536) == 4 &&
                  q4g_dec_g32_pick(q4g_dec_bf16_v2_classes, 1023, 16) == 1 &&
                  q4g_dec_g32_pick(q4g_dec_bf16_v2_classes, 8192, 1537) == 1,
              "BF16 decode shape classes");
static_assert(q4g_dec_g32_pick(q4g_dec_i8g128_classes, 4096, 320) == 8 &&
                  q4g_dec_g32_pick(q4g_dec_i8g128_classes, 4096, 512) == 4 &&
                  q4g_dec_g32_pick(q4g_dec_i8g128_classes, 2048, 768) == 4 &&
                  q4g_dec_g32_pick(q4g_dec_i8g128_classes, 4096, 768) == 4 &&
                  q4g_dec_g32_pick(q4g_dec_i8g128_classes, 2047, 16) == 1 &&
                  q4g_dec_g32_pick(q4g_dec_i8g128_classes, 8192, 769) == 1,
              "8-bit decode shape classes");

// Paired with a caps-driven NT planner (128 vs 256) that preserves identical per-row reduction trees.
inline int q4g_dec_bf16_v2_g32(int n_in, int tot_out) {
    return q4g_dec_g32_pick(q4g_dec_bf16_v2_classes, n_in, tot_out);
}

inline int q4g_dec_bf16_v2_nt(int g32, int tot_out, int n_cu) {
    if (g32 == 8) {
        return 256;
    }
    const int rpb256 = 8 / g32;
    const int g256   = (tot_out + rpb256 - 1) / rpb256;
    const int want   = n_cu > 0 ? 2 * n_cu : 0;
    return (want > 0 && g256 < want) ? 128 : 256;
}

}  // namespace

void q4g_dec_bf16_v2(q4g_stream_t s, const q4a_mm & a, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) n_cu;
    throw q4::error("dec_bf16_v2: requires sub-group width >= 32");
#else
    q4a_check_mm(a, "gemv");
    const int    tc   = q4_gemv_tc(a.T);
    const int    g32  = q4g_dec_bf16_v2_g32(a.w.n_in, a.w.n_out);
    const int    nt   = q4g_dec_bf16_v2_nt(g32, a.w.n_out, n_cu);
    const int    rpb  = (nt / 32) / g32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = g32 == 1 ? 0u : (size_t) ((nt / 16) * tc) * sizeof(float);
    void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_BF16V2_PICK(TC)                                                                      \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_bf16_v2_entry<128, 1, TC> : &q4k_dec_bf16_v2_entry<256, 1, TC>) \
      : g32 == 4 ? (nt == 128 ? &q4k_dec_bf16_v2_entry<128, 4, TC> : &q4k_dec_bf16_v2_entry<256, 4, TC>) \
                 : &q4k_dec_bf16_v2_entry<256, 8, TC>;
    switch (tc) {
        case 1: Q4_DEC_BF16V2_PICK(1); break;
        case 2: Q4_DEC_BF16V2_PICK(2); break;
        case 4: Q4_DEC_BF16V2_PICK(4); break;
        default: Q4_DEC_BF16V2_PICK(8); break;
    }
#undef Q4_DEC_BF16V2_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

void q4g_dec_bf16_v2_multi(q4g_stream_t s, const q4a_mm * a, int n, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) n;
    (void) n_cu;
    throw q4::error("dec_bf16_v2_multi: requires sub-group width >= 32");
#else
    q4a_mm b[4]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv");
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const int    tc   = q4_gemv_tc(a[0].T);
    const int    g32  = q4g_dec_bf16_v2_g32(a[0].w.n_in, tot_out);
    const int    nt   = q4g_dec_bf16_v2_nt(g32, tot_out, n_cu);
    const int    rpb  = (nt / 32) / g32;
    const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
    const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
    const int    s2   = n >= 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
    const int    s3   = n >= 4 ? (b[3].w.n_out + rpb - 1) / rpb : 0;
    const size_t qlds = g32 == 1 ? 0u : (size_t) ((nt / 16) * tc) * sizeof(float);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (q4g_dec_hip_is_gfx1151()) {
        q4a_dec_slot_hip sl[4] = {};
        bool             all_i8 = true;
        for (int i = 0; i < n; ++i) {
            sl[i].data      = b[i].w.data;
            sl[i].row_bytes = b[i].w.row_bytes;
            sl[i].y         = b[i].y;
            sl[i].y2        = b[i].y2;
            sl[i].col_scale = b[i].col_scale;
            sl[i].n_out     = b[i].w.n_out;
            sl[i].ldy       = b[i].ldy;
            sl[i].ldy2      = b[i].ldy2;
            sl[i].n_lo      = b[i].n_lo;
            sl[i].type      = b[i].w.type;
            sl[i].epi       = b[i].epi;
            sl[i].alpha     = b[i].alpha;
            if (b[i].w.type != q4::T_I8G128) {
                all_i8 = false;
            }
        }
        void (*kh)(const float *, int32_t, int32_t, int32_t, const q4a_dec_slot_hip, const q4a_dec_slot_hip,
                   const q4a_dec_slot_hip, const q4a_dec_slot_hip, int, int, int) = nullptr;
#define Q4_DEC_MIXV2M_HIP_PICK(TC, AI8)                                                                                \
    kh = g32 == 1 ? (nt == 128 ? &q4k_dec_mixed_v2_multi_hip_entry<128, 1, TC, AI8>                                    \
                               : &q4k_dec_mixed_v2_multi_hip_entry<256, 1, TC, AI8>)                                   \
       : g32 == 4 ? (nt == 128 ? &q4k_dec_mixed_v2_multi_hip_entry<128, 4, TC, AI8>                                    \
                               : &q4k_dec_mixed_v2_multi_hip_entry<256, 4, TC, AI8>)                                   \
                  : &q4k_dec_mixed_v2_multi_hip_entry<256, 8, TC, AI8>;
        if (all_i8) {
            switch (tc) {
                case 1: Q4_DEC_MIXV2M_HIP_PICK(1, true); break;
                case 2: Q4_DEC_MIXV2M_HIP_PICK(2, true); break;
                case 4: Q4_DEC_MIXV2M_HIP_PICK(4, true); break;
                default: Q4_DEC_MIXV2M_HIP_PICK(8, true); break;
            }
        } else {
            switch (tc) {
                case 1: Q4_DEC_MIXV2M_HIP_PICK(1, false); break;
                case 2: Q4_DEC_MIXV2M_HIP_PICK(2, false); break;
                case 4: Q4_DEC_MIXV2M_HIP_PICK(4, false); break;
                default: Q4_DEC_MIXV2M_HIP_PICK(8, false); break;
            }
        }
#undef Q4_DEC_MIXV2M_HIP_PICK
        Q4_LAUNCH(kh, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), qlds, s, b[0].x, b[0].ldx,
                  b[0].w.n_in, b[0].T, sl[0], sl[1], sl[2], sl[3], s0, s1, s2);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, const q4a_mm, int, int, int) = nullptr;
#define Q4_DEC_BF16V2M_PICK(TC)                                                                                     \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_bf16_v2_multi_entry<128, 1, TC> : &q4k_dec_bf16_v2_multi_entry<256, 1, TC>) \
      : g32 == 4 ? (nt == 128 ? &q4k_dec_bf16_v2_multi_entry<128, 4, TC> : &q4k_dec_bf16_v2_multi_entry<256, 4, TC>) \
                 : &q4k_dec_bf16_v2_multi_entry<256, 8, TC>;
    switch (tc) {
        case 1: Q4_DEC_BF16V2M_PICK(1); break;
        case 2: Q4_DEC_BF16V2M_PICK(2); break;
        case 4: Q4_DEC_BF16V2M_PICK(4); break;
        default: Q4_DEC_BF16V2M_PICK(8); break;
    }
#undef Q4_DEC_BF16V2M_PICK
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], b[3], s0, s1,
              s2);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

void q4g_dec_bf16_v2_swiglu(q4g_stream_t s, const q4a_mm & a, const float * shgu, int32_t ld_shgu, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) shgu;
    (void) ld_shgu;
    (void) n_cu;
    throw q4::error("dec_bf16_v2_swiglu: requires sub-group width >= 32");
#else
    q4a_check_mm(a, "gemv");
    const int    tc   = q4_gemv_tc(a.T);
    const int    nt   = q4g_dec_bf16_v2_nt(1, a.w.n_out, n_cu);
    const int    rpb  = nt / 32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = (size_t) tc * (size_t) a.w.n_in * sizeof(float);
    void (*k)(const q4a_mm, const float *, int32_t) = nullptr;
#define Q4_DEC_BF16V2SW_PICK(TC)                                                                        \
    k = (nt == 128) ? &q4k_dec_bf16_v2_swiglu_entry<128, TC> : &q4k_dec_bf16_v2_swiglu_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_BF16V2SW_PICK(1); break;
        case 2: Q4_DEC_BF16V2SW_PICK(2); break;
        case 4: Q4_DEC_BF16V2SW_PICK(4); break;
        default: Q4_DEC_BF16V2SW_PICK(8); break;
    }
#undef Q4_DEC_BF16V2SW_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a, shgu, ld_shgu);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

void q4g_quant_i8g128(q4g_stream_t s, const float * x, int32_t ldx, int32_t T, int32_t n_in, uint8_t * y) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) x;
    (void) ldx;
    (void) T;
    (void) n_in;
    (void) y;
    throw q4::error("quant_i8g128: requires sub-group width >= 32");
#else
    const uint64_t rb = q4_i8g128_row_bytes(n_in);
    const dim3     gr((unsigned) (n_in / 128), (unsigned) ((T + 7) / 8), 1u);
    auto *         k = &q4k_quant_i8g128_entry<q4k_dec_nt>;
    Q4_LAUNCH(k, gr, dim3((unsigned) q4k_dec_nt), 0u, s, x, ldx, T, n_in, y, rb);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

namespace {

inline int q4g_dec_i8g128_nt(int tot_out, int n_cu) {
    const int want = n_cu > 0 ? 2 * n_cu : 0;
    if (want > 0) {
        if ((tot_out + 7) / 8 >= want) {
            return 256;
        }
        if ((tot_out + 3) / 4 >= want) {
            return 128;
        }
        return 64;
    }
    return tot_out >= 1024 ? 256 : 128;
}

inline void q4a_check_i8g128(const q4a_mm & a, const char * what, bool need_x = true) {
    if (a.w.type != q4::T_I8G128 || a.w.n_in <= 0 || (a.w.n_in % 128) != 0 || a.w.n_out < 0 ||
        a.w.row_bytes != q4_i8g128_row_bytes(a.w.n_in) || a.T < 1 || a.T > 8 || a.w.data == nullptr ||
        a.y == nullptr || (need_x && (a.x == nullptr || a.ldx < a.w.n_in))) {
        throw q4::error(std::string(what) + ": invalid T_I8G128 launch arguments");
    }
}

}  // namespace

void q4g_dec_i8g128(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) xq;
    (void) n_cu;
    throw q4::error("dec_i8g128: requires sub-group width >= 32");
#else
    q4a_check_i8g128(a, "dec_i8g128");
    const int      tc   = q4_gemv_tc(a.T);
    const int      nt   = q4g_dec_i8g128_nt(a.w.n_out, n_cu);
    const int      rpb  = nt / 32;
    const int      grid = (a.w.n_out + rpb - 1) / rpb;
    const uint64_t rb   = q4_i8g128_row_bytes(a.w.n_in);
    void (*k)(const q4a_mm, const uint8_t *, uint64_t) = nullptr;
#define Q4_DEC_I8_PICK(TC)                                                                         \
    k = nt == 64  ? &q4k_dec_i8g128_entry<64, TC>                                                  \
      : nt == 128 ? &q4k_dec_i8g128_entry<128, TC>                                                 \
                  : &q4k_dec_i8g128_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8_PICK(1); break;
        case 2: Q4_DEC_I8_PICK(2); break;
        case 4: Q4_DEC_I8_PICK(4); break;
        default: Q4_DEC_I8_PICK(8); break;
    }
#undef Q4_DEC_I8_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), 0u, s, a, xq, rb);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

void q4g_dec_i8g128_multi(q4g_stream_t s, const q4a_mm * a, int n, const uint8_t * xq, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) n;
    (void) xq;
    (void) n_cu;
    throw q4::error("dec_i8g128_multi: requires sub-group width >= 32");
#else
    q4a_mm b[4]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_i8g128(a[i], "dec_i8g128_multi");
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const int      tc  = q4_gemv_tc(a[0].T);
    const int      nt  = q4g_dec_i8g128_nt(tot_out, n_cu);
    const int      rpb = nt / 32;
    const int      s0  = (b[0].w.n_out + rpb - 1) / rpb;
    const int      s1  = (b[1].w.n_out + rpb - 1) / rpb;
    const int      s2  = n >= 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
    const int      s3  = n >= 4 ? (b[3].w.n_out + rpb - 1) / rpb : 0;
    const uint64_t rb  = q4_i8g128_row_bytes(a[0].w.n_in);
    void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, const q4a_mm, const uint8_t *, uint64_t, int, int, int) =
        nullptr;
#define Q4_DEC_I8M_PICK(TC)                                                                        \
    k = nt == 64  ? &q4k_dec_i8g128_multi_entry<64, TC>                                            \
      : nt == 128 ? &q4k_dec_i8g128_multi_entry<128, TC>                                           \
                  : &q4k_dec_i8g128_multi_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8M_PICK(1); break;
        case 2: Q4_DEC_I8M_PICK(2); break;
        case 4: Q4_DEC_I8M_PICK(4); break;
        default: Q4_DEC_I8M_PICK(8); break;
    }
#undef Q4_DEC_I8M_PICK
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), 0u, s, b[0], b[1], b[2], b[3], xq, rb, s0,
              s1, s2);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

void q4g_dec_i8g128_fused(q4g_stream_t s, const q4a_mm & a, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) n_cu;
    throw q4::error("dec_i8g128_fused: requires sub-group width >= 32");
#else
    q4a_check_i8g128(a, "dec_i8g128_fused");
    const int    tc   = q4_gemv_tc(a.T);
    const int    nt   = q4g_dec_i8g128_nt(a.w.n_out, n_cu);
    const int    rpb  = nt / 32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = (size_t) a.T * (size_t) q4_i8g128_row_bytes(a.w.n_in);
    void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_I8F_PICK(TC)                                                                        \
    k = nt == 64  ? &q4k_dec_i8g128_fused_entry<64, TC>                                            \
      : nt == 128 ? &q4k_dec_i8g128_fused_entry<128, TC>                                           \
                  : &q4k_dec_i8g128_fused_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8F_PICK(1); break;
        case 2: Q4_DEC_I8F_PICK(2); break;
        case 4: Q4_DEC_I8F_PICK(4); break;
        default: Q4_DEC_I8F_PICK(8); break;
    }
#undef Q4_DEC_I8F_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

void q4g_dec_i8g128_multi_fused(q4g_stream_t s, const q4a_mm * a, int n, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) n;
    (void) n_cu;
    throw q4::error("dec_i8g128_multi_fused: requires sub-group width >= 32");
#else
    q4a_mm b[4]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_i8g128(a[i], "dec_i8g128_multi_fused");
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const int    tc   = q4_gemv_tc(a[0].T);
    const int    nt   = q4g_dec_i8g128_nt(tot_out, n_cu);
    const int    rpb  = nt / 32;
    const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
    const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
    const int    s2   = n >= 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
    const int    s3   = n >= 4 ? (b[3].w.n_out + rpb - 1) / rpb : 0;
    const size_t qlds = (size_t) a[0].T * (size_t) q4_i8g128_row_bytes(a[0].w.n_in);
    void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, const q4a_mm, int, int, int) = nullptr;
#define Q4_DEC_I8MF_PICK(TC)                                                                       \
    k = nt == 64  ? &q4k_dec_i8g128_multi_fused_entry<64, TC>                                      \
      : nt == 128 ? &q4k_dec_i8g128_multi_fused_entry<128, TC>                                     \
                  : &q4k_dec_i8g128_multi_fused_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8MF_PICK(1); break;
        case 2: Q4_DEC_I8MF_PICK(2); break;
        case 4: Q4_DEC_I8MF_PICK(4); break;
        default: Q4_DEC_I8MF_PICK(8); break;
    }
#undef Q4_DEC_I8MF_PICK
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], b[3], s0, s1,
              s2);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

void q4g_dec_i8g128_swiglu(q4g_stream_t s, const q4a_mm & a, const float * shgu, int32_t ld_shgu, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) shgu;
    (void) ld_shgu;
    (void) n_cu;
    throw q4::error("dec_i8g128_swiglu: requires sub-group width >= 32");
#else
    q4a_check_i8g128(a, "dec_i8g128_swiglu", false);
    const int    tc     = q4_gemv_tc(a.T);
    const int    nt     = q4g_dec_bf16_v2_nt(1, a.w.n_out, n_cu);
    const int    rpb    = nt / 32;
    const int    full_g = (a.w.n_out + rpb - 1) / rpb;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    // Prefer 2-adjacent-row-per-warp MR=2 (hoists BOTH rows' streaming weights before Phase 1 SwiGLU + float4 gp/up)
    // when n_in <= 512 and half-grid fills >= n_cu SMs (e.g. N=2048 -> 128 CTAs).
    if (a.w.n_in <= 512 && nt == 256 && n_cu > 0 && full_g >= 2 * n_cu) {
        const int    gx256 = (a.w.n_out + 15) / 16;
        const int    nt2   = (gx256 < 2 * n_cu) ? 128 : 256;
        const int    gx2   = (nt2 == 128) ? ((a.w.n_out + 7) / 8) : gx256;
        const size_t qlds  = (size_t) tc * (size_t) q4_i8g128_row_bytes(a.w.n_in);
        void (*k2)(const q4a_mm, const float *, int32_t) = nullptr;
        if (nt2 == 128) {
            switch (tc) {
                case 1: k2 = &q4k_dec_i8g128_swiglu_mr2_entry<128, 1>; break;
                case 2: k2 = &q4k_dec_i8g128_swiglu_mr2_entry<128, 2>; break;
                case 4: k2 = &q4k_dec_i8g128_swiglu_mr2_entry<128, 4>; break;
                default: k2 = &q4k_dec_i8g128_swiglu_mr2_entry<128, 8>; break;
            }
        } else {
            switch (tc) {
                case 1: k2 = &q4k_dec_i8g128_swiglu_mr2_entry<256, 1>; break;
                case 2: k2 = &q4k_dec_i8g128_swiglu_mr2_entry<256, 2>; break;
                case 4: k2 = &q4k_dec_i8g128_swiglu_mr2_entry<256, 4>; break;
                default: k2 = &q4k_dec_i8g128_swiglu_mr2_entry<256, 8>; break;
            }
        }
        Q4_LAUNCH(k2, dim3((unsigned) gx2), dim3((unsigned) nt2), qlds, s, a, shgu, ld_shgu);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    const int    grid   = (n_cu > 0 && full_g >= 2 * n_cu && (full_g & 1) == 0) ? (full_g / 2) : full_g;
#else
    const int    grid   = full_g;
#endif
    const size_t qlds   = (size_t) tc * (size_t) q4_i8g128_row_bytes(a.w.n_in);
    void (*k)(const q4a_mm, const float *, int32_t) = nullptr;
#define Q4_DEC_I8SW_PICK(TC)                                                                       \
    k = (nt == 128) ? &q4k_dec_i8g128_swiglu_entry<128, TC> : &q4k_dec_i8g128_swiglu_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8SW_PICK(1); break;
        case 2: Q4_DEC_I8SW_PICK(2); break;
        case 4: Q4_DEC_I8SW_PICK(4); break;
        default: Q4_DEC_I8SW_PICK(8); break;
    }
#undef Q4_DEC_I8SW_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a, shgu, ld_shgu);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

inline int q4g_dec_i8g128_f32x_g32(int n_in, int tot_out) {
    return q4g_dec_g32_pick(q4g_dec_i8g128_classes, n_in, tot_out);
}

void q4g_dec_i8g128_f32x(q4g_stream_t s, const q4a_mm & a, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) n_cu;
    throw q4::error("dec_i8g128_f32x: requires sub-group width >= 32");
#else
    q4a_check_i8g128(a, "dec_i8g128_f32x");
    const int    tc   = q4_gemv_tc(a.T);
    const int    g32  = q4g_dec_i8g128_f32x_g32(a.w.n_in, a.w.n_out);
    const int    nt   = q4g_dec_bf16_v2_nt(g32, a.w.n_out, n_cu);
    const int    rpb  = (nt / 32) / g32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = g32 == 1 ? 0u : (size_t) ((nt / 16) * tc) * sizeof(float);
    void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_I8F32_PICK(TC)                                                                           \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_i8g128_f32x_entry<128, 1, TC> : &q4k_dec_i8g128_f32x_entry<256, 1, TC>) \
      : g32 == 4 ? (nt == 128 ? &q4k_dec_i8g128_f32x_entry<128, 4, TC> : &q4k_dec_i8g128_f32x_entry<256, 4, TC>) \
                 : &q4k_dec_i8g128_f32x_entry<256, 8, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8F32_PICK(1); break;
        case 2: Q4_DEC_I8F32_PICK(2); break;
        case 4: Q4_DEC_I8F32_PICK(4); break;
        default: Q4_DEC_I8F32_PICK(8); break;
    }
#undef Q4_DEC_I8F32_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

void q4g_dec_mixed_v2_multi(q4g_stream_t s, const q4a_mm * a, int n, int n_cu, float * sk_part, uint32_t * sk_done,
                            int32_t sk_cap_rt) {
#if !defined(Q4_GPU_CUDA) || defined(Q4_GPU_EMU)
    (void) sk_part;
    (void) sk_done;
    (void) sk_cap_rt;
#endif
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) n;
    (void) n_cu;
    throw q4::error("dec_mixed_v2_multi: requires sub-group width >= 32");
#else
    q4a_mm b[4]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        if (a[i].w.type == q4::T_I8G128) {
            q4a_check_i8g128(a[i], "dec_mixed_v2_multi");
        } else {
            q4a_check_mm(a[i], "gemv");
        }
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const int    tc   = q4_gemv_tc(a[0].T);
    const int    g32  = q4g_dec_i8g128_f32x_g32(a[0].w.n_in, tot_out);
    const int    nt   = q4g_dec_bf16_v2_nt(g32, tot_out, n_cu);
    const int    rpb  = (nt / 32) / g32;
    const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
    const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
    const int    s2   = n >= 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
    const int    s3   = n >= 4 ? (b[3].w.n_out + rpb - 1) / rpb : 0;
    const size_t qlds = g32 == 1 ? 0u : (size_t) ((nt / 16) * tc) * sizeof(float);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (q4g_dec_hip_is_gfx1151()) {
        q4a_dec_slot_hip sl[4] = {};
        bool             all_i8 = true;
        for (int i = 0; i < n; ++i) {
            sl[i].data      = b[i].w.data;
            sl[i].row_bytes = b[i].w.row_bytes;
            sl[i].y         = b[i].y;
            sl[i].y2        = b[i].y2;
            sl[i].col_scale = b[i].col_scale;
            sl[i].n_out     = b[i].w.n_out;
            sl[i].ldy       = b[i].ldy;
            sl[i].ldy2      = b[i].ldy2;
            sl[i].n_lo      = b[i].n_lo;
            sl[i].type      = b[i].w.type;
            sl[i].epi       = b[i].epi;
            sl[i].alpha     = b[i].alpha;
            if (b[i].w.type != q4::T_I8G128) {
                all_i8 = false;
            }
        }
        void (*kh)(const float *, int32_t, int32_t, int32_t, const q4a_dec_slot_hip, const q4a_dec_slot_hip,
                   const q4a_dec_slot_hip, const q4a_dec_slot_hip, int, int, int) = nullptr;
#define Q4_DEC_MIXV2M_HIP_PICK(TC, AI8)                                                                                \
    kh = g32 == 1 ? (nt == 128 ? &q4k_dec_mixed_v2_multi_hip_entry<128, 1, TC, AI8>                                    \
                               : &q4k_dec_mixed_v2_multi_hip_entry<256, 1, TC, AI8>)                                   \
       : g32 == 4 ? (nt == 128 ? &q4k_dec_mixed_v2_multi_hip_entry<128, 4, TC, AI8>                                    \
                               : &q4k_dec_mixed_v2_multi_hip_entry<256, 4, TC, AI8>)                                   \
                  : &q4k_dec_mixed_v2_multi_hip_entry<256, 8, TC, AI8>;
        if (all_i8) {
            switch (tc) {
                case 1: Q4_DEC_MIXV2M_HIP_PICK(1, true); break;
                case 2: Q4_DEC_MIXV2M_HIP_PICK(2, true); break;
                case 4: Q4_DEC_MIXV2M_HIP_PICK(4, true); break;
                default: Q4_DEC_MIXV2M_HIP_PICK(8, true); break;
            }
        } else {
            switch (tc) {
                case 1: Q4_DEC_MIXV2M_HIP_PICK(1, false); break;
                case 2: Q4_DEC_MIXV2M_HIP_PICK(2, false); break;
                case 4: Q4_DEC_MIXV2M_HIP_PICK(4, false); break;
                default: Q4_DEC_MIXV2M_HIP_PICK(8, false); break;
            }
        }
#undef Q4_DEC_MIXV2M_HIP_PICK
        Q4_LAUNCH(kh, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), qlds, s, b[0].x, b[0].ldx,
                  b[0].w.n_in, b[0].T, sl[0], sl[1], sl[2], sl[3], s0, s1, s2);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, const q4a_mm, int, int, int) = nullptr;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    // All four specialisations below share this translation unit and the same __CUDA_ARCH__ >= 700
    // guard. Probe one entry per device, including its virtual architecture (older PTX can JIT on
    // a newer GPU with empty bodies). Keep the original grid for the generic fallback below.
    static q4g_cuda_cap_cache multi_cap;
    if (q4g_dec_mixed_v2_multi_use_fast(
            n_cu, tc, g32,
            multi_cap.query(&q4k_dec_mixed_v2_split_mr2_multi_entry<256, 2>, 70, 0u, q4g_peer_context_generation()))) {
        bool all_i8 = true;
        bool all_ok = true;
        for (int i = 0; i < n; ++i) {
            if (b[i].w.type == q4::T_I8G128) {
                continue;
            }
            all_i8 = false;
            if (g32 == 1 && b[i].w.type == q4::T_BF16 && (((uintptr_t) b[i].w.data & 15u) == 0u) &&
                ((b[i].w.row_bytes & 15u) == 0u) && ((b[i].w.n_in & 7) == 0)) {
                continue;
            }
            all_ok = false;
            break;
        }
        bool all_k8192 = true;
        for (int i = 0; i < n; ++i) {
            if (b[i].w.n_in != 8192) {
                all_k8192 = false;
            }
        }
        if (all_i8 && all_k8192 && g32 == 8 && (tc == 2 || tc == 4) &&
            sk_part != nullptr && sk_done != nullptr && sk_cap_rt > 0) {
            const int rt0   = (b[0].w.n_out + 7) / 8;
            const int rt1   = (b[1].w.n_out + 7) / 8;
            const int rt2   = n >= 3 ? (b[2].w.n_out + 7) / 8 : 0;
            const int rt3   = n >= 4 ? (b[3].w.n_out + 7) / 8 : 0;
            const int rt_g  = rt0 + rt1 + rt2 + rt3;
            if (rt_g > 0 && rt_g <= sk_cap_rt) {
                const size_t sk_lds = (size_t) (tc * 512 + 4) * sizeof(float);
                if (tc == 2) {
                    Q4_LAUNCH((q4k_dec_i8g128_f32x_smem_sk_multi_entry<2>), dim3((unsigned) rt_g, 8u, 1u), dim3(128u),
                              sk_lds, s, b[0], b[1], b[2], b[3], rt0, rt1, rt2, sk_part, sk_done);
                } else {
                    Q4_LAUNCH((q4k_dec_i8g128_f32x_smem_sk_multi_entry<4>), dim3((unsigned) rt_g, 8u, 1u), dim3(128u),
                              sk_lds, s, b[0], b[1], b[2], b[3], rt0, rt1, rt2, sk_part, sk_done);
                }
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
        }
        if (all_ok && all_i8) {
            const int mr4_r  = rpb * 4;
            const int m4s0   = (b[0].w.n_out + mr4_r - 1) / mr4_r;
            const int m4s1   = (b[1].w.n_out + mr4_r - 1) / mr4_r;
            const int m4s2   = n >= 3 ? (b[2].w.n_out + mr4_r - 1) / mr4_r : 0;
            const int m4s3   = n >= 4 ? (b[3].w.n_out + mr4_r - 1) / mr4_r : 0;
            const int m4_g   = m4s0 + m4s1 + m4s2 + m4s3;
            if (m4_g >= 2 * n_cu && tc <= 4) {
                const size_t m4_lds = g32 == 1 ? 0u : (size_t) (4 * (nt / 16) * tc) * sizeof(float);
#define Q4_DEC_I8MR4_PICK(TC)                                                                                                      \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_i8g128_f32x_mr4_multi_entry<128, 1, TC, false> : &q4k_dec_i8g128_f32x_mr4_multi_entry<256, 1, TC, false>) \
                 : &q4k_dec_i8g128_f32x_mr4_multi_entry<256, 8, TC, false>;
                switch (tc) {
                    case 2: Q4_DEC_I8MR4_PICK(2); break;
                    default: Q4_DEC_I8MR4_PICK(4); break;
                }
#undef Q4_DEC_I8MR4_PICK
                Q4_LAUNCH(k, dim3((unsigned) m4_g), dim3((unsigned) nt), m4_lds, s, b[0], b[1], b[2], b[3], m4s0, m4s1,
                          m4s2);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
        }
        if (!all_i8 && all_ok && g32 == 1) {
            auto blk_of = [&](const q4a_mm & m) -> int {
                const int eff_r = (m.w.type == q4::T_I8G128) ? (rpb * 2) : rpb;
                return (m.w.n_out + eff_r - 1) / eff_r;
            };
            const int sm0   = blk_of(b[0]);
            const int sm1   = blk_of(b[1]);
            const int sm2   = n >= 3 ? blk_of(b[2]) : 0;
            const int sm3   = n >= 4 ? blk_of(b[3]) : 0;
            const int sm_g  = sm0 + sm1 + sm2 + sm3;
            if (sm_g >= n_cu) {
#define Q4_DEC_SPLMR2_PICK(TC)                                                                                        \
    k = (nt == 128) ? &q4k_dec_mixed_v2_split_mr2_multi_entry<128, TC> : &q4k_dec_mixed_v2_split_mr2_multi_entry<256, TC>;
                switch (tc) {
                    case 2: Q4_DEC_SPLMR2_PICK(2); break;
                    case 4: Q4_DEC_SPLMR2_PICK(4); break;
                    default: Q4_DEC_SPLMR2_PICK(8); break;
                }
#undef Q4_DEC_SPLMR2_PICK
                Q4_LAUNCH(k, dim3((unsigned) sm_g), dim3((unsigned) nt), 0u, s, b[0], b[1], b[2], b[3], sm0, sm1, sm2);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
        }
        if (all_i8) {
            int       m_nt  = nt;
            int       m_rpb = rpb * 2;
            int       ms0   = (b[0].w.n_out + m_rpb - 1) / m_rpb;
            int       ms1   = (b[1].w.n_out + m_rpb - 1) / m_rpb;
            int       ms2   = n >= 3 ? (b[2].w.n_out + m_rpb - 1) / m_rpb : 0;
            int       ms3   = n >= 4 ? (b[3].w.n_out + m_rpb - 1) / m_rpb : 0;
            int       m_grid = ms0 + ms1 + ms2 + ms3;
            if (g32 == 1 && m_nt == 256 && m_grid < 2 * n_cu) {
                m_nt   = 128;
                m_rpb  = 8;
                ms0    = (b[0].w.n_out + m_rpb - 1) / m_rpb;
                ms1    = (b[1].w.n_out + m_rpb - 1) / m_rpb;
                ms2    = n >= 3 ? (b[2].w.n_out + m_rpb - 1) / m_rpb : 0;
                ms3    = n >= 4 ? (b[3].w.n_out + m_rpb - 1) / m_rpb : 0;
                m_grid = ms0 + ms1 + ms2 + ms3;
            }
            if (m_grid >= n_cu) {
                const size_t m_lds = g32 == 1 ? 0u : (size_t) (2 * (m_nt / 16) * tc) * sizeof(float);
#define Q4_DEC_I8MR2_PICK(TC)                                                                                                          \
    k = g32 == 1 ? (m_nt == 128 ? &q4k_dec_i8g128_f32x_mr2_multi_entry<128, 1, TC, false, 2> : &q4k_dec_i8g128_f32x_mr2_multi_entry<256, 1, TC, false, 2>) \
                 : &q4k_dec_i8g128_f32x_mr2_multi_entry<256, 8, TC, false, 2>;
                switch (tc) {
                    case 2: Q4_DEC_I8MR2_PICK(2); break;
                    case 4: Q4_DEC_I8MR2_PICK(4); break;
                    default: Q4_DEC_I8MR2_PICK(8); break;
                }
#undef Q4_DEC_I8MR2_PICK
                Q4_LAUNCH(k, dim3((unsigned) m_grid), dim3((unsigned) m_nt), m_lds, s, b[0], b[1], b[2], b[3], ms0, ms1,
                          ms2);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
        }
    }
#endif
#define Q4_DEC_MIXV2M_PICK(TC)                                                                                        \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_mixed_v2_multi_entry<128, 1, TC> : &q4k_dec_mixed_v2_multi_entry<256, 1, TC>) \
      : g32 == 4 ? (nt == 128 ? &q4k_dec_mixed_v2_multi_entry<128, 4, TC> : &q4k_dec_mixed_v2_multi_entry<256, 4, TC>) \
                 : &q4k_dec_mixed_v2_multi_entry<256, 8, TC>;
    switch (tc) {
        case 1: Q4_DEC_MIXV2M_PICK(1); break;
        case 2: Q4_DEC_MIXV2M_PICK(2); break;
        case 4: Q4_DEC_MIXV2M_PICK(4); break;
        default: Q4_DEC_MIXV2M_PICK(8); break;
    }
#undef Q4_DEC_MIXV2M_PICK
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], b[3], s0, s1,
              s2);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_dec_i8g128_f32x_multi(q4g_stream_t s, const q4a_mm * a, int n, int n_cu) {
    q4a_mm b[4]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_i8g128(a[i], "dec_i8g128_f32x_multi");
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const int    tc   = q4_gemv_tc(a[0].T);
    const int    g32  = q4g_dec_i8g128_f32x_g32(a[0].w.n_in, tot_out);
    const int    nt   = q4g_dec_bf16_v2_nt(g32, tot_out, n_cu);
    const int    rpb  = (nt / 32) / g32;
    const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
    const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
    const int    s2   = n >= 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
    const int    s3   = n >= 4 ? (b[3].w.n_out + rpb - 1) / rpb : 0;
    const size_t qlds = g32 == 1 ? 0u : (size_t) ((nt / 16) * tc) * sizeof(float);
    void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, const q4a_mm, int, int, int) = nullptr;
#define Q4_DEC_I8F32M_PICK(TC)                                                                                              \
    k = g32 == 1 ? (nt == 128 ? &q4k_dec_i8g128_f32x_multi_entry<128, 1, TC> : &q4k_dec_i8g128_f32x_multi_entry<256, 1, TC>) \
      : g32 == 4 ? (nt == 128 ? &q4k_dec_i8g128_f32x_multi_entry<128, 4, TC> : &q4k_dec_i8g128_f32x_multi_entry<256, 4, TC>) \
                 : &q4k_dec_i8g128_f32x_multi_entry<256, 8, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8F32M_PICK(1); break;
        case 2: Q4_DEC_I8F32M_PICK(2); break;
        case 4: Q4_DEC_I8F32M_PICK(4); break;
        default: Q4_DEC_I8F32M_PICK(8); break;
    }
#undef Q4_DEC_I8F32M_PICK
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2 + s3)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], b[3], s0, s1,
              s2);
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

void q4g_dec_i8g128_swiglu_f32(q4g_stream_t s, const q4a_mm & a, const float * shgu, int32_t ld_shgu, int n_cu) {
#if defined(Q4_GPU_EMU) && Q4_EMU_WARP < 32
    (void) s;
    (void) a;
    (void) shgu;
    (void) ld_shgu;
    (void) n_cu;
    throw q4::error("dec_i8g128_swiglu_f32: requires sub-group width >= 32");
#else
    q4a_check_i8g128(a, "dec_i8g128_swiglu_f32", false);
    const int    tc   = q4_gemv_tc(a.T);
    const int    nt   = q4g_dec_bf16_v2_nt(1, a.w.n_out, n_cu);
    const int    rpb  = nt / 32;
    const int    grid = (a.w.n_out + rpb - 1) / rpb;
    const size_t qlds = (size_t) tc * (size_t) a.w.n_in * sizeof(float);
    void (*k)(const q4a_mm, const float *, int32_t) = nullptr;
#define Q4_DEC_I8SWF32_PICK(TC)                                                                         \
    k = (nt == 128) ? &q4k_dec_i8g128_swiglu_f32_entry<128, TC> : &q4k_dec_i8g128_swiglu_f32_entry<256, TC>;
    switch (tc) {
        case 1: Q4_DEC_I8SWF32_PICK(1); break;
        case 2: Q4_DEC_I8SWF32_PICK(2); break;
        case 4: Q4_DEC_I8SWF32_PICK(4); break;
        default: Q4_DEC_I8SWF32_PICK(8); break;
    }
#undef Q4_DEC_I8SWF32_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a, shgu, ld_shgu);
    Q4G_CHECK(Q4G(GetLastError)());
#endif
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
void q4g_dec_q8_0_q8x_t16(q4g_stream_t s, const q4a_mm & a) {
    const unsigned grid = (unsigned) ((a.w.n_out + 3) / 4);
    if (grid == 0u || a.T <= 0) {
        return;
    }
    const int    tc  = a.T <= 4 ? 4 : (a.T <= 8 ? 8 : 16);
    const size_t lds = (size_t) tc * (64u + 8u) * sizeof(float) + 4u * 272u;
    if (tc == 4) {
        Q4_LAUNCH((q4k_dec_q8_0_q8x_t16_entry<4>), dim3(grid), dim3(128u), lds, s, a);
    } else if (tc == 8) {
        Q4_LAUNCH((q4k_dec_q8_0_q8x_t16_entry<8>), dim3(grid), dim3(128u), lds, s, a);
    } else {
        Q4_LAUNCH((q4k_dec_q8_0_q8x_t16_entry<16>), dim3(grid), dim3(128u), lds, s, a);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

void q4g_dec_mm(q4g_stream_t s, const q4a_mm & a, int scale_cu) {
    q4a_check_mm(a, "gemv");
    const int    tc  = q4_gemv_tc(a.T);
    const size_t lds = (size_t) (16 * tc) * sizeof(float);
    if (a.w.type == q4::T_F32) {
        const int g32 = q4g_dec_f32_g32(a.w.n_out, a.w.n_in, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb  = 8 / g32;
        const int grid = (a.w.n_out + rpb - 1) / rpb;
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_F32_PICK(TC)                                                                         \
    k = g32 == 1 ? &q4k_dec_f32_entry<1, TC>                                                        \
      : g32 == 4 ? &q4k_dec_f32_entry<4, TC>                                                        \
                 : &q4k_dec_f32_entry<8, TC>;
        switch (tc) {
            case 1: Q4_DEC_F32_PICK(1); break;
            case 2: Q4_DEC_F32_PICK(2); break;
            case 4: Q4_DEC_F32_PICK(4); break;
            default: Q4_DEC_F32_PICK(8); break;
        }
#undef Q4_DEC_F32_PICK
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), qlds, s, a);
    } else if (a.w.type == q4::T_BF16) {
        const int g32 = q4g_dec_f32_g32(a.w.n_out, a.w.n_in, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb  = 8 / g32;
        const int grid = (a.w.n_out + rpb - 1) / rpb;
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_BF16_PICK(TC)                                                                        \
    k = g32 == 1 ? &q4k_dec_bf16_entry<1, TC>                                                       \
      : g32 == 4 ? &q4k_dec_bf16_entry<4, TC>                                                       \
                 : &q4k_dec_bf16_entry<8, TC>;
        switch (tc) {
            case 1: Q4_DEC_BF16_PICK(1); break;
            case 2: Q4_DEC_BF16_PICK(2); break;
            case 4: Q4_DEC_BF16_PICK(4); break;
            default: Q4_DEC_BF16_PICK(8); break;
        }
#undef Q4_DEC_BF16_PICK
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), qlds, s, a);
    } else if (a.w.type == q4::T_Q4_K) {
        const int nb = a.w.n_in / 256;
#if defined(Q4_GPU_CUDA)
        if (tc == 1) {
            const int    g16  = q4g_dec_qk_g(a.w.n_out, nb, scale_cu);
            const int    nt   = g16 == 1 ? 64 : 128;
            const int    rpb  = (nt / 16) / g16;
            const int    grid = (a.w.n_out + rpb - 1) / rpb;
            const size_t qlds = g16 == 1 ? 0u : 16u * sizeof(float);
            void (*k)(const q4a_mm) = g16 == 1 ? &q4k_dec_q4k_hw16_entry<64, 1, 1>
                                    : g16 == 2 ? &q4k_dec_q4k_hw16_entry<128, 2, 1>
                                               : &q4k_dec_q4k_hw16_entry<128, 4, 1>;
            Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        const int g32 = q4g_dec_qk_g(a.w.n_out, nb, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#endif
        const int    rpb   = 8 / g32;
        const int    grid  = (a.w.n_out + rpb - 1) / rpb;
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_Q4K_PICK(TC)                                                                         \
    k = g32 == 1 ? &q4k_dec_q4k_entry<1, TC>                                                        \
      : g32 == 2 ? &q4k_dec_q4k_entry<2, TC>                                                        \
                 : &q4k_dec_q4k_entry<4, TC>;
        switch (tc) {
            case 1: Q4_DEC_Q4K_PICK(1); break;
            case 2: Q4_DEC_Q4K_PICK(2); break;
            case 4: Q4_DEC_Q4K_PICK(4); break;
            default: Q4_DEC_Q4K_PICK(8); break;
        }
#undef Q4_DEC_Q4K_PICK
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), qlds, s, a);
    } else if (a.w.type == q4::T_Q5_K) {
        const int nb = a.w.n_in / 256;
#if defined(Q4_GPU_CUDA)
        if (tc == 1) {
            const int    g16  = q4g_dec_qk_g(a.w.n_out, nb, scale_cu);
            const int    nt   = g16 == 1 ? 64 : 128;
            const int    rpb  = (nt / 16) / g16;
            const int    grid = (a.w.n_out + rpb - 1) / rpb;
            const size_t qlds = g16 == 1 ? 0u : 16u * sizeof(float);
            void (*k)(const q4a_mm) = g16 == 1 ? &q4k_dec_q5k_hw16_entry<64, 1, 1>
                                    : g16 == 2 ? &q4k_dec_q5k_hw16_entry<128, 2, 1>
                                               : &q4k_dec_q5k_hw16_entry<128, 4, 1>;
            Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) nt), qlds, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        const int g32 = q4g_dec_qk_g(a.w.n_out, nb, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb  = 8 / g32;
        const int grid = (a.w.n_out + rpb - 1) / rpb;
        void (*k)(const q4a_mm) = nullptr;
#define Q4_DEC_Q5K_PICK(TC)                                                                         \
    k = g32 == 1 ? &q4k_dec_q5k_entry<1, TC>                                                        \
      : g32 == 2 ? &q4k_dec_q5k_entry<2, TC>                                                        \
                 : &q4k_dec_q5k_entry<4, TC>;
        switch (tc) {
            case 1: Q4_DEC_Q5K_PICK(1); break;
            case 2: Q4_DEC_Q5K_PICK(2); break;
            case 4: Q4_DEC_Q5K_PICK(4); break;
            default: Q4_DEC_Q5K_PICK(8); break;
        }
#undef Q4_DEC_Q5K_PICK
        Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), qlds, s, a);
    } else if (a.w.type == q4::T_Q8_0) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if ((a.w.n_in / 32) < 16) {
            void (*ks)(const q4a_mm) = nullptr;
            switch (tc) {
                case 1: ks = &q4k_dec_q8_0_smallk_hip_entry<1>; break;
                case 2: ks = &q4k_dec_q8_0_smallk_hip_entry<2>; break;
                case 4: ks = &q4k_dec_q8_0_smallk_hip_entry<4>; break;
                default: ks = &q4k_dec_q8_0_smallk_hip_entry<8>; break;
            }
            Q4_LAUNCH(ks, dim3((unsigned) ((a.w.n_out + 31) / 32)), dim3((unsigned) q4k_dec_nt), 0u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        const q4g_dec_hip_caps_t hcaps = q4g_dec_hip_caps();
        if (hcaps.tiled_q8_ok && a.w.n_out >= 256 && (a.w.n_in / 32) >= 16) {
            if (a.w.n_out >= 1024) {
                const size_t tlds = (size_t) tc * 512u * sizeof(float);
                const int    rpw  = q4g_dec_hip_q8_rpw(a.w.n_out, tc, scale_cu, hcaps);
                const unsigned grid = (rpw == 4) ? (unsigned) ((a.w.n_out + 31) / 32)
                                                 : (unsigned) ((a.w.n_out + 15) / 16);
                void (*kt)(const q4a_mm) = nullptr;
                if (rpw == 4) {
                    switch (tc) {
                        case 1: kt = &q4k_dec_q8_0_w1_hip_tiled_entry<1, 4>; break;
                        case 2: kt = &q4k_dec_q8_0_w1_hip_tiled_entry<2, 4>; break;
                        case 4: kt = &q4k_dec_q8_0_w1_hip_tiled_entry<4, 4>; break;
                        default: kt = &q4k_dec_q8_0_w1_hip_tiled_entry<8, 4>; break;
                    }
                } else {
                    switch (tc) {
                        case 1: kt = &q4k_dec_q8_0_w1_hip_tiled_entry<1, 2>; break;
                        case 2: kt = &q4k_dec_q8_0_w1_hip_tiled_entry<2, 2>; break;
                        case 4: kt = &q4k_dec_q8_0_w1_hip_tiled_entry<4, 2>; break;
                        default: kt = &q4k_dec_q8_0_w1_hip_tiled_entry<8, 2>; break;
                    }
                }
                Q4_LAUNCH(kt, dim3(grid), dim3((unsigned) q4k_dec_nt), tlds, s, a);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
            void (*kw)(const q4a_mm) = nullptr;
            switch (tc) {
                case 1: kw = &q4k_dec_q8_0_w1_hip_entry<1>; break;
                case 2: kw = &q4k_dec_q8_0_w1_hip_entry<2>; break;
                case 4: kw = &q4k_dec_q8_0_w1_hip_entry<4>; break;
                default: kw = &q4k_dec_q8_0_w1_hip_entry<8>; break;
            }
            const unsigned grid = (unsigned) ((a.w.n_out + 7) / 8);
            Q4_LAUNCH(kw, dim3(grid), dim3((unsigned) q4k_dec_nt), 0u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        void (*k)(const q4a_mm) = nullptr;
        switch (tc) {
            case 1: k = &q4k_dec_q8_0_entry<8, 1>; break;
            case 2: k = &q4k_dec_q8_0_entry<8, 2>; break;
            case 4: k = &q4k_dec_q8_0_entry<8, 4>; break;
            default: k = &q4k_dec_q8_0_entry<8, 8>; break;
        }
        Q4_LAUNCH(k, dim3((unsigned) a.w.n_out), dim3((unsigned) q4k_dec_nt), lds, s, a);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    } else if (a.w.type == q4::T_Q4_0) {
        void (*kw)(const q4a_mm) = nullptr;
        switch (tc) {
            case 1: kw = &q4k_dec_q4_0_w1_hip_entry<1>; break;
            case 2: kw = &q4k_dec_q4_0_w1_hip_entry<2>; break;
            case 4: kw = &q4k_dec_q4_0_w1_hip_entry<4>; break;
            default: kw = &q4k_dec_q4_0_w1_hip_entry<8>; break;
        }
        const unsigned grid = (unsigned) ((a.w.n_out + 7) / 8);
        Q4_LAUNCH(kw, dim3(grid), dim3((unsigned) q4k_dec_nt), 0u, s, a);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
#endif
    } else {
        throw q4::error("q4g_dec_mm: unsupported type");
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_dec_mm_multi(q4g_stream_t s, const q4a_mm * a, int n, int scale_cu) {
    q4a_mm b[3]    = {};
    int    tot_out = 0;
    for (int i = 0; i < n; ++i) {
        q4a_check_mm(a[i], "gemv");
        b[i] = a[i];
        tot_out += a[i].w.n_out;
    }
    const uint32_t ty  = a[0].w.type;
    const int      tc  = q4_gemv_tc(a[0].T);
    const size_t   lds = (size_t) (16 * tc) * sizeof(float);
    if (ty == q4::T_F32) {
        const int g32 = q4g_dec_f32_g32(tot_out, a[0].w.n_in, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb = 8 / g32;
        const int s0  = (b[0].w.n_out + rpb - 1) / rpb;
        const int s1  = (b[1].w.n_out + rpb - 1) / rpb;
        const int s2  = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
#define Q4_DEC_F32M_PICK(TC)                                                                        \
    k = g32 == 1 ? &q4k_dec_f32_multi_entry<1, TC>                                                  \
      : g32 == 4 ? &q4k_dec_f32_multi_entry<4, TC>                                                  \
                 : &q4k_dec_f32_multi_entry<8, TC>;
        switch (tc) {
            case 1: Q4_DEC_F32M_PICK(1); break;
            case 2: Q4_DEC_F32M_PICK(2); break;
            case 4: Q4_DEC_F32M_PICK(4); break;
            default: Q4_DEC_F32M_PICK(8); break;
        }
#undef Q4_DEC_F32M_PICK
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), qlds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_BF16) {
        const int g32 = q4g_dec_f32_g32(tot_out, a[0].w.n_in, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb = 8 / g32;
        const int s0  = (b[0].w.n_out + rpb - 1) / rpb;
        const int s1  = (b[1].w.n_out + rpb - 1) / rpb;
        const int s2  = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
#define Q4_DEC_BF16M_PICK(TC)                                                                       \
    k = g32 == 1 ? &q4k_dec_bf16_multi_entry<1, TC>                                                 \
      : g32 == 4 ? &q4k_dec_bf16_multi_entry<4, TC>                                                 \
                 : &q4k_dec_bf16_multi_entry<8, TC>;
        switch (tc) {
            case 1: Q4_DEC_BF16M_PICK(1); break;
            case 2: Q4_DEC_BF16M_PICK(2); break;
            case 4: Q4_DEC_BF16M_PICK(4); break;
            default: Q4_DEC_BF16M_PICK(8); break;
        }
#undef Q4_DEC_BF16M_PICK
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), qlds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_Q4_K) {
        const int nb = a[0].w.n_in / 256;
#if defined(Q4_GPU_CUDA)
        if (tc == 1) {
            const int    g16  = q4g_dec_qk_g(tot_out, nb, scale_cu);
            const int    nt   = g16 == 1 ? 64 : 128;
            const int    rpb  = (nt / 16) / g16;
            const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
            const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
            const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
            const size_t qlds = g16 == 1 ? 0u : 16u * sizeof(float);
            void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) =
                g16 == 1 ? &q4k_dec_q4k_multi_hw16_entry<64, 1, 1>
              : g16 == 2 ? &q4k_dec_q4k_multi_hw16_entry<128, 2, 1>
                         : &q4k_dec_q4k_multi_hw16_entry<128, 4, 1>;
            Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], s0, s1);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        const int g32 = q4g_dec_qk_g(tot_out, nb, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = (g32 == 1 ? (size_t) (256 * tc) : (size_t) (16 * tc)) * sizeof(float);
#endif
        const int    rpb  = 8 / g32;
        const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
        const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
        const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
#define Q4_DEC_Q4KM_PICK(TC)                                                                        \
    k = g32 == 1 ? &q4k_dec_q4k_multi_entry<1, TC>                                                  \
      : g32 == 2 ? &q4k_dec_q4k_multi_entry<2, TC>                                                  \
                 : &q4k_dec_q4k_multi_entry<4, TC>;
        switch (tc) {
            case 1: Q4_DEC_Q4KM_PICK(1); break;
            case 2: Q4_DEC_Q4KM_PICK(2); break;
            case 4: Q4_DEC_Q4KM_PICK(4); break;
            default: Q4_DEC_Q4KM_PICK(8); break;
        }
#undef Q4_DEC_Q4KM_PICK
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), qlds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_Q5_K) {
        const int nb = a[0].w.n_in / 256;
#if defined(Q4_GPU_CUDA)
        if (tc == 1) {
            const int    g16  = q4g_dec_qk_g(tot_out, nb, scale_cu);
            const int    nt   = g16 == 1 ? 64 : 128;
            const int    rpb  = (nt / 16) / g16;
            const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
            const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
            const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
            const size_t qlds = g16 == 1 ? 0u : 16u * sizeof(float);
            void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) =
                g16 == 1 ? &q4k_dec_q5k_multi_hw16_entry<64, 1, 1>
              : g16 == 2 ? &q4k_dec_q5k_multi_hw16_entry<128, 2, 1>
                         : &q4k_dec_q5k_multi_hw16_entry<128, 4, 1>;
            Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) nt), qlds, s, b[0], b[1], b[2], s0, s1);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        const int g32 = q4g_dec_qk_g(tot_out, nb, scale_cu);
#if defined(Q4_GPU_HIP)
        const size_t qlds = g32 == 1 ? 0u : lds;
#else
        const size_t qlds = lds;
#endif
        const int rpb = 8 / g32;
        const int s0  = (b[0].w.n_out + rpb - 1) / rpb;
        const int s1  = (b[1].w.n_out + rpb - 1) / rpb;
        const int s2  = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
#define Q4_DEC_Q5KM_PICK(TC)                                                                        \
    k = g32 == 1 ? &q4k_dec_q5k_multi_entry<1, TC>                                                  \
      : g32 == 2 ? &q4k_dec_q5k_multi_entry<2, TC>                                                  \
                 : &q4k_dec_q5k_multi_entry<4, TC>;
        switch (tc) {
            case 1: Q4_DEC_Q5KM_PICK(1); break;
            case 2: Q4_DEC_Q5KM_PICK(2); break;
            case 4: Q4_DEC_Q5KM_PICK(4); break;
            default: Q4_DEC_Q5KM_PICK(8); break;
        }
#undef Q4_DEC_Q5KM_PICK
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), qlds, s, b[0], b[1], b[2], s0, s1);
    } else if (ty == q4::T_Q8_0) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        const q4g_dec_hip_caps_t hcaps = q4g_dec_hip_caps();
        if (hcaps.tiled_q8_ok && tot_out >= 128 && (a[0].w.n_in / 32) >= 16) {
            if (tot_out >= 2048) {
                const size_t tlds = (size_t) tc * 512u * sizeof(float);
                const int    rpw  = q4g_dec_hip_q8_rpw(tot_out, tc, scale_cu, hcaps);
                const int    rpb  = 8 * rpw;
                const int    s0   = (b[0].w.n_out + rpb - 1) / rpb;
                const int    s1   = (b[1].w.n_out + rpb - 1) / rpb;
                const int    s2   = n == 3 ? (b[2].w.n_out + rpb - 1) / rpb : 0;
                void (*kt)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
                if (rpw == 4) {
                    switch (tc) {
                        case 1: kt = &q4k_dec_q8_0_w1_hip_tiled_multi_entry<1, 4>; break;
                        case 2: kt = &q4k_dec_q8_0_w1_hip_tiled_multi_entry<2, 4>; break;
                        case 4: kt = &q4k_dec_q8_0_w1_hip_tiled_multi_entry<4, 4>; break;
                        default: kt = &q4k_dec_q8_0_w1_hip_tiled_multi_entry<8, 4>; break;
                    }
                } else {
                    switch (tc) {
                        case 1: kt = &q4k_dec_q8_0_w1_hip_tiled_multi_entry<1, 2>; break;
                        case 2: kt = &q4k_dec_q8_0_w1_hip_tiled_multi_entry<2, 2>; break;
                        case 4: kt = &q4k_dec_q8_0_w1_hip_tiled_multi_entry<4, 2>; break;
                        default: kt = &q4k_dec_q8_0_w1_hip_tiled_multi_entry<8, 2>; break;
                    }
                }
                Q4_LAUNCH(kt, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), tlds, s, b[0], b[1], b[2],
                          s0, s1);
                Q4G_CHECK(Q4G(GetLastError)());
                return;
            }
            const int s0 = (b[0].w.n_out + 7) / 8;
            const int s1 = (b[1].w.n_out + 7) / 8;
            const int s2 = n == 3 ? (b[2].w.n_out + 7) / 8 : 0;
            void (*kw)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
            switch (tc) {
                case 1: kw = &q4k_dec_q8_0_w1_hip_multi_entry<1>; break;
                case 2: kw = &q4k_dec_q8_0_w1_hip_multi_entry<2>; break;
                case 4: kw = &q4k_dec_q8_0_w1_hip_multi_entry<4>; break;
                default: kw = &q4k_dec_q8_0_w1_hip_multi_entry<8>; break;
            }
            Q4_LAUNCH(kw, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), 0u, s, b[0], b[1], b[2], s0,
                      s1);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
#endif
        const int s0 = b[0].w.n_out;
        const int s1 = b[1].w.n_out;
        const int s2 = n == 3 ? b[2].w.n_out : 0;
        void (*k)(const q4a_mm, const q4a_mm, const q4a_mm, int, int) = nullptr;
        switch (tc) {
            case 1: k = &q4k_dec_q8_0_multi_entry<8, 1>; break;
            case 2: k = &q4k_dec_q8_0_multi_entry<8, 2>; break;
            case 4: k = &q4k_dec_q8_0_multi_entry<8, 4>; break;
            default: k = &q4k_dec_q8_0_multi_entry<8, 8>; break;
        }
        Q4_LAUNCH(k, dim3((unsigned) (s0 + s1 + s2)), dim3((unsigned) q4k_dec_nt), lds, s, b[0], b[1], b[2], s0, s1);
    } else {
        throw q4::error("q4g_dec_mm_multi: unsupported type");
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_shexp_gu_swiglu(q4g_stream_t s, const q4a_mm & gate, const q4a_mm & up, float * y, int scale_cu) {
    q4a_check_mm(gate, "gemv");
    q4a_check_mm(up, "gemv");
    const int tc = q4_gemv_tc(gate.T);
#if defined(Q4_GPU_CUDA)
    if (gate.w.type == q4::T_Q8_0) {
        void (*kq)(const q4a_mm, const q4a_mm, float *) = nullptr;
        switch (tc) {
            case 1: kq = &q4k_shexp_gu_swiglu_q8_0_cu_entry<1>; break;
            case 2: kq = &q4k_shexp_gu_swiglu_q8_0_cu_entry<2>; break;
            case 4: kq = &q4k_shexp_gu_swiglu_q8_0_cu_entry<4>; break;
            default: kq = &q4k_shexp_gu_swiglu_q8_0_cu_entry<8>; break;
        }
        const size_t red_lds = (size_t) (32 * tc) * sizeof(float);
        Q4_LAUNCH(kq, dim3((unsigned) gate.w.n_out), dim3((unsigned) q4k_dec_nt), red_lds, s, gate, up, y);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    const int g32 = q4g_shexp_g32(gate.w.n_out, scale_cu);
    const int    rpb  = 8 / g32;
    const int    grid = (gate.w.n_out + rpb - 1) / rpb;
    const size_t lds  = (size_t) (32 * tc) * sizeof(float);
    void (*k)(const q4a_mm, const q4a_mm, float *) = nullptr;
#define Q4_SH_PICK(TC) k = g32 == 2 ? &q4k_shexp_gu_swiglu_q5k_entry<2, TC> : &q4k_shexp_gu_swiglu_q5k_entry<4, TC>;
    switch (tc) {
        case 1: Q4_SH_PICK(1); break;
        case 2: Q4_SH_PICK(2); break;
        case 4: Q4_SH_PICK(4); break;
        default: Q4_SH_PICK(8); break;
    }
#undef Q4_SH_PICK
    Q4_LAUNCH(k, dim3((unsigned) grid), dim3((unsigned) q4k_dec_nt), lds, s, gate, up, y);
    Q4G_CHECK(Q4G(GetLastError)());
}

// ================================================================================================================
// T_I8G128 INT8 Tensor Core IMMA prompt path (cc >= 8.0 hardware + w32 emulation): per-device capability probe,
// FITQ-only start-up self-check, launch counter, and dense GEMM / fused 4-stream HC up-mix launchers.

namespace {

std::atomic<uint64_t> & q4g_i8g128_imma_launch_counter() {
    static std::atomic<uint64_t> c{0};
    return c;
}

#if Q4K_I8G128_IMMA_HOST_ENABLED

enum class q4g_i8_imma_mode : int {
    auto_mode       = 0,
    off             = 1,
    on              = 2,
    force_unchecked = 3,
};

// "force_unchecked" (skipping the start-up self-check) is a test hook: only test builds accept it from the env.
constexpr bool q4g_i8_imma_force_unchecked_default =
#    if defined(Q4_GPU_EMU) || defined(Q4_TEST_BUILD)
    true;
#    else
    false;
#    endif

q4g_i8_imma_mode q4g_i8_imma_parse_mode(const char * e,
                                        bool allow_force_unchecked = q4g_i8_imma_force_unchecked_default) {
    if (e == nullptr || *e == '\0' || std::strcmp(e, "auto") == 0) {
        return q4g_i8_imma_mode::auto_mode;
    }
    if (std::strcmp(e, "off") == 0 || std::strcmp(e, "0") == 0) {
        return q4g_i8_imma_mode::off;
    }
    if (std::strcmp(e, "on") == 0 || std::strcmp(e, "1") == 0) {
        return q4g_i8_imma_mode::on;
    }
    if (std::strcmp(e, "force_unchecked") == 0) {
        return allow_force_unchecked ? q4g_i8_imma_mode::force_unchecked : q4g_i8_imma_mode::auto_mode;
    }
    return q4g_i8_imma_mode::auto_mode;
}

q4g_i8_imma_mode q4g_i8_imma_env_mode() {
    const char * e = std::getenv("MAYA_Q4_DENSE8_IMMA");
    if (e != nullptr && *e != '\0') {
        return q4g_i8_imma_parse_mode(e);
    }
    return q4g_i8_imma_parse_mode(std::getenv("MAYA_Q4_FITQ_IMMA"));
}

bool q4g_i8g128_imma_hw_capable() {
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static q4g_cuda_cap_cache c_128_64;
    static q4g_cuda_cap_cache c_64_128;
    static q4g_cuda_cap_cache c_32_64;
    static q4g_cuda_cap_cache c_mix4;
    const uint64_t            gen = q4g_peer_context_generation();
    const bool                ok =
        c_128_64.query(&q4k_i8g128_imma_gemm_entry<128, 64, 256>, 80, q4k_i8g128_imma_gemm_lds(128, 64), gen) &&
        c_64_128.query(&q4k_i8g128_imma_gemm_entry<64, 128, 256>, 80, q4k_i8g128_imma_gemm_lds(64, 128), gen) &&
        c_32_64.query(&q4k_i8g128_imma_gemm_entry<32, 64, 128>, 80, q4k_i8g128_imma_gemm_lds(32, 64), gen) &&
        c_mix4.query(&q4k_i8g128_imma_hc_mix4_entry<256>, 80, q4k_i8g128_imma_hc_mix4_lds(), gen);
    if (ok) {
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_i8g128_imma_gemm_entry<128, 64, 256>,
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_i8g128_imma_gemm_entry<64, 128, 256>,
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_i8g128_imma_hc_mix4_entry<256, false>,
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_i8g128_imma_hc_mix4_entry<256, true>,
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_i8g128_imma_dual_m128_entry<true, false>,
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_i8g128_imma_dual_m128_entry<true, true>,
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    }
    return ok;
#    else
    return true;
#    endif
}

struct q4g_i8_imma_sc_cache_t {
    std::mutex          mu;
    std::atomic<int8_t> state[64] = {};  // 0 = unchecked, 1 = failed (fallback), 2 = passed
};

q4g_i8_imma_sc_cache_t & q4g_i8_imma_sc_cache() {
    static q4g_i8_imma_sc_cache_t c;
    return c;
}

bool q4g_i8_imma_launch_gemm_raw(q4g_stream_t s, int32_t bm, int32_t bn, const q4a_i8g128_imma_gemm & ga) {
    q4g_i8g128_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
    const unsigned grid_x = (unsigned) (((ga.mm.w.n_out + bm - 1) / bm) * ((ga.mm.T + bn - 1) / bn));
    const size_t   lds    = q4k_i8g128_imma_gemm_lds(bm, bn);
    if (bm == 128 && bn == 64) {
        auto * k = &q4k_i8g128_imma_gemm_entry<128, 64, 256>;
        Q4_LAUNCH(k, dim3(grid_x, 1u, 1u), dim3(256u), lds, s, ga);
    } else if (bm == 64 && bn == 128) {
        auto * k = &q4k_i8g128_imma_gemm_entry<64, 128, 256>;
        Q4_LAUNCH(k, dim3(grid_x, 1u, 1u), dim3(256u), lds, s, ga);
    } else {
        auto * k = &q4k_i8g128_imma_gemm_entry<32, 64, 128>;
        Q4_LAUNCH(k, dim3(grid_x, 1u, 1u), dim3(128u), lds, s, ga);
    }
    return Q4G(GetLastError)() == Q4G(Success);
}

bool q4g_i8_imma_launch_mix4_raw(q4g_stream_t s, const q4a_i8g128_imma_hc_mix4 & ma, bool fast_act = false) {
    q4g_i8g128_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
    const dim3   grid((unsigned) ((ma.mix.n_embd + 31) / 32), (unsigned) ((ma.mix.T + 63) / 64), 1u);
    const size_t lds = q4k_i8g128_imma_hc_mix4_lds();
    if (fast_act) {
        auto * k = &q4k_i8g128_imma_hc_mix4_entry<256, true>;
        Q4_LAUNCH(k, grid, dim3(256u), lds, s, ma);
    } else {
        auto * k = &q4k_i8g128_imma_hc_mix4_entry<256, false>;
        Q4_LAUNCH(k, grid, dim3(256u), lds, s, ma);
    }
    return Q4G(GetLastError)() == Q4G(Success);
}

q4k_i8_imma_chk::chk_status q4g_i8_imma_run_selfcheck(bool inject_fault = false, bool record_cache = true,
                                                      q4k_i8_imma_chk::i8g128_selftest_coverage * out_cov = nullptr,
                                                      bool loud_on_fail = false, bool inject_alloc_fail = false) {
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        return q4k_i8_imma_chk::chk_status::mismatch_or_err;
    }
    auto &                      cache = q4g_i8_imma_sc_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    if (record_cache && !inject_fault && !inject_alloc_fail && out_cov == nullptr) {
        const int8_t cur = cache.state[dev].load(std::memory_order_acquire);
        if (cur != 0) {
            if (cur != 2 && loud_on_fail) {
                std::fprintf(stderr,
                             "[dense8] IMMA=on requested on device %d, but the T_I8G128 INT8 IMMA self-check "
                             "previously failed on this device; using portable fallback path\n",
                             dev);
            }
            return cur == 2 ? q4k_i8_imma_chk::chk_status::passed : q4k_i8_imma_chk::chk_status::mismatch_or_err;
        }
    }
    auto lg = [](int32_t bm, int32_t bn, const q4a_i8g128_imma_gemm & ga) -> bool {
        return q4g_i8_imma_launch_gemm_raw(nullptr, bm, bn, ga);
    };
    auto lm = [](const q4a_i8g128_imma_hc_mix4 & ma) -> bool {
        return q4g_i8_imma_launch_mix4_raw(nullptr, ma);
    };
    std::string                       why;
    const q4k_i8_imma_chk::chk_status st =
        q4k_i8_imma_chk::run_i8g128_imma_selftest(lg, lm, why, inject_fault, out_cov, inject_alloc_fail);
    if (st == q4k_i8_imma_chk::chk_status::alloc_failed) {
        (void) Q4G(GetLastError)();
        if (record_cache || loud_on_fail) {
            std::fprintf(stderr,
                         "[dense8] device %d: T_I8G128 INT8 IMMA self-check skipped due to temporary memory "
                         "allocation failure (%s); using portable fallback path for this load\n",
                         dev, why.c_str());
        }
        return st;
    }
    if (st != q4k_i8_imma_chk::chk_status::passed) {
        (void) Q4G(GetLastError)();
        if (loud_on_fail) {
            std::fprintf(stderr,
                         "[dense8] IMMA=on requested on device %d, but T_I8G128 INT8 IMMA self-check failed (%s); "
                         "using portable fallback path\n",
                         dev, why.c_str());
        } else if (record_cache) {
            std::fprintf(stderr,
                         "[dense8] device %d: T_I8G128 INT8 IMMA self-check failed (%s); using portable fallback path\n",
                         dev, why.c_str());
        }
        if (record_cache) {
            cache.state[dev].store(1, std::memory_order_release);
        }
        return st;
    }
    if (record_cache) {
        cache.state[dev].store(2, std::memory_order_release);
    }
    return st;
}

void q4g_i8_imma_prepare_mode(q4_gpu_caps * caps, q4g_i8_imma_mode mode, bool inject_fault = false,
                              bool inject_alloc_fail = false) {
    if (caps == nullptr) {
        return;
    }
    int dev = 0;
    (void) Q4G(GetDevice)(&dev);
    if (mode == q4g_i8_imma_mode::off) {
        caps->i8g128_imma_state = caps->has_sm80_mma ? 3 : 0;
        return;
    }
    const bool hw_ok = caps->has_sm80_mma && q4g_i8g128_imma_hw_capable();
    if (!hw_ok) {
        if (mode == q4g_i8_imma_mode::on || mode == q4g_i8_imma_mode::force_unchecked) {
            const char * mname = (mode == q4g_i8_imma_mode::on) ? "on" : "force_unchecked";
            std::fprintf(stderr,
                         "[dense8] IMMA=%s requested on device %d, but device capability (cc %d.%d) or compiled "
                         "sm_80+ binary probe is not met; using portable fallback path\n",
                         mname, dev, caps->cc_major, caps->cc_minor);
            caps->i8g128_imma_state = 1;
        } else {
            caps->i8g128_imma_state = 0;
        }
        return;
    }
    if (mode == q4g_i8_imma_mode::force_unchecked) {
        std::fprintf(stderr,
                     "[dense8] device %d: IMMA=force_unchecked (test-only): skipping T_I8G128 INT8 IMMA self-check\n",
                     dev);
        caps->i8g128_imma_state = 4;
        return;
    }
    const bool                        loud = (mode == q4g_i8_imma_mode::on);
    const q4k_i8_imma_chk::chk_status st =
        q4g_i8_imma_run_selfcheck(inject_fault, /*record_cache=*/!inject_fault, nullptr, loud, inject_alloc_fail);
    caps->i8g128_imma_state = (st == q4k_i8_imma_chk::chk_status::passed) ? 2 : 1;
}

bool q4g_i8g128_imma_ready(q4g_stream_t s, const q4_gpu_caps * caps) {
    if (caps == nullptr || !caps->has_sm80_mma) {
        return false;
    }
    if (caps->i8g128_imma_state == 2 || caps->i8g128_imma_state == 4) {
        return true;
    }
    if (caps->i8g128_imma_state == 1 || caps->i8g128_imma_state == 3) {
        return false;
    }
    const q4g_i8_imma_mode mode = q4g_i8_imma_env_mode();
    if (mode == q4g_i8_imma_mode::off || !q4g_i8g128_imma_hw_capable()) {
        return false;
    }
    if (mode == q4g_i8_imma_mode::force_unchecked) {
        return true;
    }
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        return false;
    }
    const int8_t cur = q4g_i8_imma_sc_cache().state[dev].load(std::memory_order_acquire);
    if (cur != 0) {
        return cur == 2;
    }
    Q4G(StreamCaptureStatus) st = Q4G(StreamCaptureStatusNone);
    if (Q4G(StreamIsCapturing)(s, &st) != Q4G(Success) || st != Q4G(StreamCaptureStatusNone)) {
        return false;
    }
    return q4g_i8_imma_run_selfcheck(false, true, nullptr, mode == q4g_i8_imma_mode::on) ==
           q4k_i8_imma_chk::chk_status::passed;
}

#endif  // Q4K_I8G128_IMMA_HOST_ENABLED

}  // namespace

uint64_t q4g_i8g128_imma_launch_count() {
    return q4g_i8g128_imma_launch_counter().load(std::memory_order_relaxed);
}

void q4g_i8g128_imma_prepare(q4_gpu_caps * caps) {
#if Q4K_I8G128_IMMA_HOST_ENABLED
    q4g_i8_imma_prepare_mode(caps, q4g_i8_imma_env_mode());
#else
    if (caps != nullptr) {
        caps->i8g128_imma_state = 0;
    }
#endif
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
static bool q4g_i8g128_p4_capable(const q4_gpu_caps * caps) {
    return caps != nullptr && caps->cc >= 61 && caps->cc < 70 && q4g_p4_compiled();
}
#endif

bool q4g_i8g128_imma_mm_supported(q4g_stream_t s, const q4a_mm & a, const q4_gpu_caps * caps) {
#if Q4K_I8G128_IMMA_HOST_ENABLED
    if (a.w.type != q4::T_I8G128 || a.w.data == nullptr || a.y == nullptr || a.cols != nullptr || a.tiles != nullptr ||
        a.T <= 0 || a.w.n_out <= 0 || a.w.n_in <= 0 || (a.w.n_in % 128) != 0) {
        return false;
    }
    if (((uintptr_t) a.w.data & 15u) != 0u || (a.w.row_bytes & 15u) != 0u ||
        a.w.row_bytes < q4_i8g128_row_bytes(a.w.n_in)) {
        return false;
    }
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (q4g_i8g128_p4_capable(caps) && a.T >= 16) {
        return true;
    }
#    endif
    return q4g_i8g128_imma_ready(s, caps);
#else
    (void) s;
    (void) a;
    (void) caps;
    return false;
#endif
}

void q4g_i8g128_imma_mm(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, const q4_gpu_caps * caps,
                        bool fast_act) {
#if Q4K_I8G128_IMMA_HOST_ENABLED
    if (a.w.type != q4::T_I8G128 || a.w.data == nullptr || a.y == nullptr || a.w.n_in <= 0 || (a.w.n_in % 128) != 0 ||
        a.w.n_out <= 0 || a.T <= 0 || a.w.row_bytes < q4_i8g128_row_bytes(a.w.n_in) ||
        ((uintptr_t) a.w.data & 15u) != 0u || (a.w.row_bytes & 15u) != 0u) {
        throw q4::error("q4g_i8g128_imma_mm: invalid T_I8G128 launch arguments");
    }
    if (xq == nullptr || ((uintptr_t) xq & 15u) != 0u) {
        throw q4::error("q4g_i8g128_imma_mm: unaligned or null xq");
    }
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (q4g_i8g128_p4_capable(caps)) {
        q4a_i8g128_imma_gemm ga{};
        ga.mm    = a;
        ga.xq    = xq;
        ga.xq_rb = q4_i8g128_row_bytes(a.w.n_in);
        ga.gm    = 1;
        if (q4g_p4_i8g128_mm(s, ga)) {
            return;
        }
    }
    if (caps != nullptr && caps->has_sm80_mma && a.w.n_out >= 256 && a.T >= 64) {
        const int     eff_cu = caps->n_cu > 0 ? caps->n_cu : q4k_i8_imma_default_cu;
        const size_t  avail  = caps->smem_per_block > 0u ? caps->smem_per_block : 49152u;
        const size_t  lds256 = q4k_i8g128_imma_dual_m256_lds(false);
        const int32_t n_m    = (a.w.n_out + 255) / 256;
        const int32_t n_n    = (a.T + 63) / 64;
        if (lds256 <= avail && (int64_t) n_m * (int64_t) n_n >= eff_cu) {
            q4g_i8g128_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
            q4a_i8g128_imma_dual da{};
            da.m0    = a;
            da.xq    = xq;
            da.xq_rb = q4_i8g128_row_bytes(a.w.n_in);
            da.gm = q4k_i8g128_imma_plan_swizzle(a.w.n_in, 256, caps);
            if (fast_act) {
                auto * k = &q4k_i8g128_imma_dual_m256_entry<false, true>;
                Q4_LAUNCH(k, dim3((unsigned) (n_m * n_n), 1u, 1u), dim3(512u), lds256, s, da);
            } else {
                auto * k = &q4k_i8g128_imma_dual_m256_entry<false, false>;
                Q4_LAUNCH(k, dim3((unsigned) (n_m * n_n), 1u, 1u), dim3(512u), lds256, s, da);
            }
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
    }
#    else
    (void) fast_act;
#    endif
    const q4k_i8_imma_tile tile = q4k_i8g128_imma_plan_tile(a.w.n_out, a.T, caps);
    q4a_i8g128_imma_gemm   ga{};
    ga.mm    = a;
    ga.xq    = xq;
    ga.xq_rb = q4_i8g128_row_bytes(a.w.n_in);
    ga.gm    = q4k_i8g128_imma_plan_swizzle(a.w.n_in, tile.bm, caps);
    if (!q4g_i8_imma_launch_gemm_raw(s, tile.bm, tile.bn, ga)) {
        Q4G_CHECK(Q4G(GetLastError)());
    }
#else
    (void) s;
    (void) a;
    (void) xq;
    (void) caps;
    (void) fast_act;
    throw q4::error("q4g_i8g128_imma_mm: not enabled on this target");
#endif
}

bool q4g_i8g128_imma_mm_pair(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, const uint8_t * xq,
                             const q4_gpu_caps * caps, bool fast_act) {
#if Q4K_I8G128_IMMA_HOST_ENABLED && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (caps == nullptr || !caps->has_sm80_mma || q4g_i8g128_p4_capable(caps) || xq == nullptr ||
        ((uintptr_t) xq & 15u) != 0u || a0.T != a1.T || a0.w.n_in != a1.w.n_in || a0.T <= 0) {
        return false;
    }
    const size_t avail  = caps->smem_per_block > 0u ? caps->smem_per_block : 49152u;
    const int    eff_cu = caps->n_cu > 0 ? caps->n_cu : q4k_i8_imma_default_cu;
    if (a0.w.n_out > 0 && a0.w.n_out <= 256 && a1.w.n_out > 0 && a1.w.n_out <= 16) {
        const int32_t n_n    = (a0.T + 63) / 64;
        const size_t  lds128 = q4k_i8g128_imma_dual_m128_lds(true);
        if ((a0.w.n_out <= 128 || n_n < eff_cu) && lds128 <= avail) {
            q4g_i8g128_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
            const int32_t        n_m = (a0.w.n_out + 127) / 128;
            q4a_i8g128_imma_dual da{};
            da.m0             = a0;
            da.m1             = a1;
            da.xq             = xq;
            da.xq_rb          = q4_i8g128_row_bytes(a0.w.n_in);
            da.gm             = n_m >= 2 ? 2 : 1;
            const unsigned gx = (unsigned) (n_m * n_n);
            if (fast_act) {
                auto * k = &q4k_i8g128_imma_dual_m128_entry<true, true>;
                Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(256u), lds128, s, da);
            } else {
                auto * k = &q4k_i8g128_imma_dual_m128_entry<true, false>;
                Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(256u), lds128, s, da);
            }
            Q4G_CHECK(Q4G(GetLastError)());
            return true;
        }
        const size_t lds = q4k_i8g128_imma_dual_m256_lds(true);
        if (lds <= avail) {
            q4g_i8g128_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
            q4a_i8g128_imma_dual da{};
            da.m0             = a0;
            da.m1             = a1;
            da.xq             = xq;
            da.xq_rb          = q4_i8g128_row_bytes(a0.w.n_in);
            da.gm             = 1;
            const unsigned gx = (unsigned) n_n;
            if (fast_act) {
                auto * k = &q4k_i8g128_imma_dual_m256_entry<true, true>;
                Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(512u), lds, s, da);
            } else {
                auto * k = &q4k_i8g128_imma_dual_m256_entry<true, false>;
                Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(512u), lds, s, da);
            }
            Q4G_CHECK(Q4G(GetLastError)());
            return true;
        }
    }
    if (a0.w.n_out > 0 && a0.w.n_out <= 32 && a1.w.n_out > 0 && a1.w.n_out <= 32) {
        const size_t lds = q4k_i8g128_imma_dual_m32_lds();
        if (lds <= avail) {
            q4g_i8g128_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
            q4a_i8g128_imma_dual da{};
            da.m0             = a0;
            da.m1             = a1;
            da.xq             = xq;
            da.xq_rb          = q4_i8g128_row_bytes(a0.w.n_in);
            const unsigned gx = (unsigned) ((a0.T + 31) / 32);
            auto *         k  = &q4k_i8g128_imma_dual_m32_entry;
            Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), lds, s, da);
            Q4G_CHECK(Q4G(GetLastError)());
            return true;
        }
    }
    return false;
#else
    (void) s;
    (void) a0;
    (void) a1;
    (void) xq;
    (void) caps;
    (void) fast_act;
    return false;
#endif
}

bool q4g_i8g128_imma_gu_swiglu_q(q4g_stream_t s, const q4a_mm & gate, const q4a_mm & up, const uint8_t * xq,
                                 uint8_t * yq_out, const q4_gpu_caps * caps, bool fast_act) {
#if Q4K_I8G128_IMMA_HOST_ENABLED && defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (caps == nullptr || !caps->has_sm80_mma || q4g_i8g128_p4_capable(caps) || xq == nullptr || yq_out == nullptr ||
        ((uintptr_t) xq & 15u) != 0u || ((uintptr_t) yq_out & 15u) != 0u || gate.T != up.T ||
        gate.w.n_in != up.w.n_in || gate.w.n_out != up.w.n_out || gate.T <= 0 || gate.w.n_out <= 0 ||
        (gate.w.n_out & 127) != 0 || (gate.w.n_in & 127) != 0 || gate.epi != q4_epi_none || up.epi != q4_epi_none) {
        return false;
    }
    const size_t avail = caps->smem_per_block > 0u ? caps->smem_per_block : 49152u;
    const size_t lds   = q4k_i8g128_imma_gu_swiglu_q_lds();
    if (lds > avail) {
        return false;
    }
    q4g_i8g128_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
    q4a_i8g128_imma_dual da{};
    da.m0               = gate;
    da.m1               = up;
    da.xq               = xq;
    da.xq_rb            = q4_i8g128_row_bytes(gate.w.n_in);
    da.gm               = q4k_i8g128_imma_plan_swizzle(gate.w.n_in, 256, caps);
    const uint64_t yq_rb = q4_i8g128_row_bytes(gate.w.n_out);
    const int32_t  n_m   = gate.w.n_out >> 7;
    const int32_t  n_n   = (gate.T + 63) / 64;
    if (fast_act) {
        auto * k = &q4k_i8g128_imma_gu_swiglu_q_entry<true>;
        Q4_LAUNCH(k, dim3((unsigned) (n_m * n_n), 1u, 1u), dim3(512u), lds, s, da, yq_out, yq_rb);
    } else {
        auto * k = &q4k_i8g128_imma_gu_swiglu_q_entry<false>;
        Q4_LAUNCH(k, dim3((unsigned) (n_m * n_n), 1u, 1u), dim3(512u), lds, s, da, yq_out, yq_rb);
    }
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) s;
    (void) gate;
    (void) up;
    (void) xq;
    (void) yq_out;
    (void) caps;
    (void) fast_act;
    return false;
#endif
}

bool q4g_i8g128_imma_hc_mix4_supported(q4g_stream_t s, const q4a_hc_mix & a, const q4_gpu_caps * caps) {
#if Q4K_I8G128_IMMA_HOST_ENABLED
    if (a.w_up.type != q4::T_I8G128 || a.w_up.data == nullptr || a.xn == nullptr || a.mixed == nullptr || a.hc != 4 ||
        a.n_embd <= 0 || a.T <= 0 || a.w_up.n_in <= 0 || (a.w_up.n_in % 128) != 0) {
        return false;
    }
    if (((uintptr_t) a.w_up.data & 15u) != 0u || (a.w_up.row_bytes & 15u) != 0u ||
        a.w_up.row_bytes < q4_i8g128_row_bytes(a.w_up.n_in)) {
        return false;
    }
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (q4g_i8g128_p4_capable(caps) && a.T >= 16) {
        return true;
    }
#    endif
    return q4g_i8g128_imma_ready(s, caps);
#else
    (void) s;
    (void) a;
    (void) caps;
    return false;
#endif
}

void q4g_i8g128_imma_hc_mix4(q4g_stream_t s, const q4a_hc_mix & a, const uint8_t * xq, const q4_gpu_caps * caps,
                             const float * res, const float * nw, const float * rstd, int32_t ldr, int32_t w_groups,
                             bool fast_act, int32_t res_fmt) {
#if Q4K_I8G128_IMMA_HOST_ENABLED
    if (xq == nullptr || ((uintptr_t) xq & 15u) != 0u) {
        throw q4::error("q4g_i8g128_imma_hc_mix4: unaligned or null xq");
    }
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (q4g_i8g128_p4_capable(caps)) {
        q4a_i8g128_imma_hc_mix4 ma{};
        ma.mix   = a;
        ma.xq    = xq;
        ma.xq_rb = q4_i8g128_row_bytes(a.w_up.n_in);
        if (q4g_p4_i8g128_hc_mix4(s, ma)) {
            return;
        }
    }
#    else
    (void) caps;
#    endif
    q4a_i8g128_imma_hc_mix4 ma{};
    ma.mix      = a;
    ma.xq       = xq;
    ma.xq_rb    = q4_i8g128_row_bytes(a.w_up.n_in);
    ma.res      = res;
    ma.nw       = nw;
    ma.rstd     = rstd;
    ma.ldr      = ldr;
    ma.w_groups = w_groups;
    ma.gm       = 1;
    ma.res_fmt  = res_fmt;
    if (!q4g_i8_imma_launch_mix4_raw(s, ma, fast_act)) {
        Q4G_CHECK(Q4G(GetLastError)());
    }
#else
    (void) s;
    (void) a;
    (void) xq;
    (void) caps;
    (void) res;
    (void) nw;
    (void) rstd;
    (void) ldr;
    (void) w_groups;
    (void) fast_act;
    (void) res_fmt;
    throw q4::error("q4g_i8g128_imma_hc_mix4: not enabled on this target");
#endif
}

#if Q4K_I8G128_IMMA_HOST_ENABLED
// Test-only hooks for emulation & unit tests (declared directly in tests).
void q4g_i8g128_imma_test_reset() {
    auto &                      cache = q4g_i8_imma_sc_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    for (int i = 0; i < 64; ++i) {
        cache.state[i].store(0, std::memory_order_release);
    }
}

void q4g_i8g128_imma_test_prepare_mode(q4_gpu_caps * caps, const char * mode_str, bool inject_fault,
                                       bool inject_alloc_fail) {
    q4g_i8_imma_prepare_mode(caps, q4g_i8_imma_parse_mode(mode_str, true), inject_fault, inject_alloc_fail);
}

int q4g_i8g128_imma_test_run_selftest(bool inject_fault, std::string & why,
                                      q4k_i8_imma_chk::i8g128_selftest_coverage * out_cov, bool inject_alloc_fail) {
    auto lg = [](int32_t bm, int32_t bn, const q4a_i8g128_imma_gemm & ga) -> bool {
        return q4g_i8_imma_launch_gemm_raw(nullptr, bm, bn, ga);
    };
    auto lm = [](const q4a_i8g128_imma_hc_mix4 & ma) -> bool {
        return q4g_i8_imma_launch_mix4_raw(nullptr, ma);
    };
    return (int) q4k_i8_imma_chk::run_i8g128_imma_selftest(lg, lm, why, inject_fault, out_cov, inject_alloc_fail);
}
#endif

void q4g_dec_mm_check() {
#define Q4_DEC_CHK_TC(FN, G, NAME)                                                                  \
    q4g_check_kernel(&FN<G, 1>, q4k_dec_nt, NAME "<" #G ", 1>");                                    \
    q4g_check_kernel(&FN<G, 2>, q4k_dec_nt, NAME "<" #G ", 2>");                                    \
    q4g_check_kernel(&FN<G, 4>, q4k_dec_nt, NAME "<" #G ", 4>");                                    \
    q4g_check_kernel(&FN<G, 8>, q4k_dec_nt, NAME "<" #G ", 8>");
    Q4_DEC_CHK_TC(q4k_dec_f32_entry, 1, "q4k_dec_f32")
    Q4_DEC_CHK_TC(q4k_dec_f32_entry, 4, "q4k_dec_f32")
    Q4_DEC_CHK_TC(q4k_dec_f32_entry, 8, "q4k_dec_f32")
    Q4_DEC_CHK_TC(q4k_dec_f32_multi_entry, 1, "q4k_dec_f32_multi")
    Q4_DEC_CHK_TC(q4k_dec_f32_multi_entry, 4, "q4k_dec_f32_multi")
    Q4_DEC_CHK_TC(q4k_dec_f32_multi_entry, 8, "q4k_dec_f32_multi")
    Q4_DEC_CHK_TC(q4k_dec_bf16_entry, 1, "q4k_dec_bf16")
    Q4_DEC_CHK_TC(q4k_dec_bf16_entry, 4, "q4k_dec_bf16")
    Q4_DEC_CHK_TC(q4k_dec_bf16_entry, 8, "q4k_dec_bf16")
    Q4_DEC_CHK_TC(q4k_dec_bf16_multi_entry, 1, "q4k_dec_bf16_multi")
    Q4_DEC_CHK_TC(q4k_dec_bf16_multi_entry, 4, "q4k_dec_bf16_multi")
    Q4_DEC_CHK_TC(q4k_dec_bf16_multi_entry, 8, "q4k_dec_bf16_multi")
    Q4_DEC_CHK_TC(q4k_dec_q4k_entry, 1, "q4k_dec_q4k")
    Q4_DEC_CHK_TC(q4k_dec_q4k_entry, 2, "q4k_dec_q4k")
    Q4_DEC_CHK_TC(q4k_dec_q4k_entry, 4, "q4k_dec_q4k")
    Q4_DEC_CHK_TC(q4k_dec_q4k_multi_entry, 1, "q4k_dec_q4k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q4k_multi_entry, 2, "q4k_dec_q4k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q4k_multi_entry, 4, "q4k_dec_q4k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q5k_entry, 1, "q4k_dec_q5k")
    Q4_DEC_CHK_TC(q4k_dec_q5k_entry, 2, "q4k_dec_q5k")
    Q4_DEC_CHK_TC(q4k_dec_q5k_entry, 4, "q4k_dec_q5k")
    Q4_DEC_CHK_TC(q4k_dec_q5k_multi_entry, 1, "q4k_dec_q5k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q5k_multi_entry, 2, "q4k_dec_q5k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q5k_multi_entry, 4, "q4k_dec_q5k_multi")
    Q4_DEC_CHK_TC(q4k_dec_q8_0_entry, 8, "q4k_dec_q8_0")
    Q4_DEC_CHK_TC(q4k_dec_q8_0_multi_entry, 8, "q4k_dec_q8_0_multi")
    Q4_DEC_CHK_TC(q4k_shexp_gu_swiglu_q5k_entry, 2, "q4k_shexp_gu_swiglu_q5k")
    Q4_DEC_CHK_TC(q4k_shexp_gu_swiglu_q5k_entry, 4, "q4k_shexp_gu_swiglu_q5k")
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_shexp_gu_swiglu_q8_0_cu_entry<1>, q4k_dec_nt, "q4k_shexp_gu_swiglu_q8_0_cu<1>");
    q4g_check_kernel(&q4k_shexp_gu_swiglu_q8_0_cu_entry<2>, q4k_dec_nt, "q4k_shexp_gu_swiglu_q8_0_cu<2>");
    q4g_check_kernel(&q4k_shexp_gu_swiglu_q8_0_cu_entry<4>, q4k_dec_nt, "q4k_shexp_gu_swiglu_q8_0_cu<4>");
    q4g_check_kernel(&q4k_shexp_gu_swiglu_q8_0_cu_entry<8>, q4k_dec_nt, "q4k_shexp_gu_swiglu_q8_0_cu<8>");
#endif
#undef Q4_DEC_CHK_TC
#define Q4_DEC_CHK_V2(FN, NT, G, NAME)                                                              \
    q4g_check_kernel(&FN<NT, G, 1>, NT, NAME "<" #NT ", " #G ", 1>");                               \
    q4g_check_kernel(&FN<NT, G, 2>, NT, NAME "<" #NT ", " #G ", 2>");                               \
    q4g_check_kernel(&FN<NT, G, 4>, NT, NAME "<" #NT ", " #G ", 4>");                               \
    q4g_check_kernel(&FN<NT, G, 8>, NT, NAME "<" #NT ", " #G ", 8>");
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 128, 1, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 256, 1, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 128, 4, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 256, 4, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_entry, 256, 8, "q4k_dec_bf16_v2")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 128, 1, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 256, 1, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 128, 4, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 256, 4, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_bf16_v2_multi_entry, 256, 8, "q4k_dec_bf16_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 128, 1, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 256, 1, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 128, 4, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 256, 4, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_entry, 256, 8, "q4k_dec_i8g128_f32x")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 128, 1, "q4k_dec_mixed_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 256, 1, "q4k_dec_mixed_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 128, 4, "q4k_dec_mixed_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 256, 4, "q4k_dec_mixed_v2_multi")
    Q4_DEC_CHK_V2(q4k_dec_mixed_v2_multi_entry, 256, 8, "q4k_dec_mixed_v2_multi")
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_multi_entry, 128, 1, "q4k_dec_i8g128_f32x_multi")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_multi_entry, 256, 1, "q4k_dec_i8g128_f32x_multi")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_multi_entry, 128, 4, "q4k_dec_i8g128_f32x_multi")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_multi_entry, 256, 4, "q4k_dec_i8g128_f32x_multi")
    Q4_DEC_CHK_V2(q4k_dec_i8g128_f32x_multi_entry, 256, 8, "q4k_dec_i8g128_f32x_multi")
#endif
#undef Q4_DEC_CHK_V2
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
#define Q4_DEC_CHK_HIPM(NT, G, AI8, NAME)                                                           \
    q4g_check_kernel(&q4k_dec_mixed_v2_multi_hip_entry<NT, G, 1, AI8>, NT, NAME "<" #NT ", " #G ", 1>"); \
    q4g_check_kernel(&q4k_dec_mixed_v2_multi_hip_entry<NT, G, 2, AI8>, NT, NAME "<" #NT ", " #G ", 2>"); \
    q4g_check_kernel(&q4k_dec_mixed_v2_multi_hip_entry<NT, G, 4, AI8>, NT, NAME "<" #NT ", " #G ", 4>"); \
    q4g_check_kernel(&q4k_dec_mixed_v2_multi_hip_entry<NT, G, 8, AI8>, NT, NAME "<" #NT ", " #G ", 8>");
    Q4_DEC_CHK_HIPM(128, 1, true, "q4k_dec_i8_multi_hip")
    Q4_DEC_CHK_HIPM(256, 1, true, "q4k_dec_i8_multi_hip")
    Q4_DEC_CHK_HIPM(128, 4, true, "q4k_dec_i8_multi_hip")
    Q4_DEC_CHK_HIPM(256, 4, true, "q4k_dec_i8_multi_hip")
    Q4_DEC_CHK_HIPM(256, 8, true, "q4k_dec_i8_multi_hip")
    Q4_DEC_CHK_HIPM(128, 1, false, "q4k_dec_mix_multi_hip")
    Q4_DEC_CHK_HIPM(256, 1, false, "q4k_dec_mix_multi_hip")
    Q4_DEC_CHK_HIPM(128, 4, false, "q4k_dec_mix_multi_hip")
    Q4_DEC_CHK_HIPM(256, 4, false, "q4k_dec_mix_multi_hip")
    Q4_DEC_CHK_HIPM(256, 8, false, "q4k_dec_mix_multi_hip")
#undef Q4_DEC_CHK_HIPM
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_entry<1>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip<1>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_entry<2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip<2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_entry<4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip<4>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_entry<8>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip<8>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_multi_entry<1>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_multi<1>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_multi_entry<2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_multi<2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_multi_entry<4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_multi<4>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_multi_entry<8>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_multi<8>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_entry<1, 2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled<1, 2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_entry<2, 2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled<2, 2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_entry<4, 2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled<4, 2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_entry<8, 2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled<8, 2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_entry<1, 4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled<1, 4>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_entry<2, 4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled<2, 4>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_entry<4, 4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled<4, 4>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_entry<8, 4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled<8, 4>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_multi_entry<1, 2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled_multi<1, 2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_multi_entry<2, 2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled_multi<2, 2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_multi_entry<4, 2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled_multi<4, 2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_multi_entry<8, 2>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled_multi<8, 2>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_multi_entry<1, 4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled_multi<1, 4>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_multi_entry<2, 4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled_multi<2, 4>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_multi_entry<4, 4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled_multi<4, 4>");
    q4g_check_kernel(&q4k_dec_q8_0_w1_hip_tiled_multi_entry<8, 4>, q4k_dec_nt, "q4k_dec_q8_0_w1_hip_tiled_multi<8, 4>");
    q4g_check_kernel(&q4k_dec_q8_0_smallk_hip_entry<1>, q4k_dec_nt, "q4k_dec_q8_0_smallk_hip<1>");
    q4g_check_kernel(&q4k_dec_q8_0_smallk_hip_entry<2>, q4k_dec_nt, "q4k_dec_q8_0_smallk_hip<2>");
    q4g_check_kernel(&q4k_dec_q8_0_smallk_hip_entry<4>, q4k_dec_nt, "q4k_dec_q8_0_smallk_hip<4>");
    q4g_check_kernel(&q4k_dec_q8_0_smallk_hip_entry<8>, q4k_dec_nt, "q4k_dec_q8_0_smallk_hip<8>");
#endif
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<128, 1>, 128, "q4k_dec_bf16_v2_swiglu<128, 1>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<128, 2>, 128, "q4k_dec_bf16_v2_swiglu<128, 2>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<128, 4>, 128, "q4k_dec_bf16_v2_swiglu<128, 4>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<128, 8>, 128, "q4k_dec_bf16_v2_swiglu<128, 8>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<256, 1>, 256, "q4k_dec_bf16_v2_swiglu<256, 1>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<256, 2>, 256, "q4k_dec_bf16_v2_swiglu<256, 2>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<256, 4>, 256, "q4k_dec_bf16_v2_swiglu<256, 4>");
    q4g_check_kernel(&q4k_dec_bf16_v2_swiglu_entry<256, 8>, 256, "q4k_dec_bf16_v2_swiglu<256, 8>");
    q4g_check_kernel(&q4k_quant_i8g128_entry<q4k_dec_nt>, q4k_dec_nt, "q4k_quant_i8g128<256>");
#define Q4_DEC_CHK_I8(FN, NT, NAME)                                                                 \
    q4g_check_kernel(&FN<NT, 1>, NT, NAME "<" #NT ", 1>");                                          \
    q4g_check_kernel(&FN<NT, 2>, NT, NAME "<" #NT ", 2>");                                          \
    q4g_check_kernel(&FN<NT, 4>, NT, NAME "<" #NT ", 4>");                                          \
    q4g_check_kernel(&FN<NT, 8>, NT, NAME "<" #NT ", 8>");
    Q4_DEC_CHK_I8(q4k_dec_i8g128_entry, 64, "q4k_dec_i8g128")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_entry, 128, "q4k_dec_i8g128")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_entry, 256, "q4k_dec_i8g128")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_multi_entry, 64, "q4k_dec_i8g128_multi")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_multi_entry, 128, "q4k_dec_i8g128_multi")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_multi_entry, 256, "q4k_dec_i8g128_multi")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_fused_entry, 64, "q4k_dec_i8g128_fused")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_fused_entry, 128, "q4k_dec_i8g128_fused")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_fused_entry, 256, "q4k_dec_i8g128_fused")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_multi_fused_entry, 64, "q4k_dec_i8g128_multi_fused")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_multi_fused_entry, 128, "q4k_dec_i8g128_multi_fused")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_multi_fused_entry, 256, "q4k_dec_i8g128_multi_fused")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_swiglu_entry, 128, "q4k_dec_i8g128_swiglu")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_swiglu_entry, 256, "q4k_dec_i8g128_swiglu")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_swiglu_f32_entry, 128, "q4k_dec_i8g128_swiglu_f32")
    Q4_DEC_CHK_I8(q4k_dec_i8g128_swiglu_f32_entry, 256, "q4k_dec_i8g128_swiglu_f32")
#undef Q4_DEC_CHK_I8
#if defined(Q4_GPU_CUDA)
    q4g_check_kernel(&q4k_dec_q4k_hw16_entry<64, 1, 1>, 64, "q4k_dec_q4k_hw16<64, 1, 1>");
    q4g_check_kernel(&q4k_dec_q4k_hw16_entry<128, 2, 1>, 128, "q4k_dec_q4k_hw16<128, 2, 1>");
    q4g_check_kernel(&q4k_dec_q4k_hw16_entry<128, 4, 1>, 128, "q4k_dec_q4k_hw16<128, 4, 1>");
    q4g_check_kernel(&q4k_dec_q4k_multi_hw16_entry<64, 1, 1>, 64, "q4k_dec_q4k_multi_hw16<64, 1, 1>");
    q4g_check_kernel(&q4k_dec_q4k_multi_hw16_entry<128, 2, 1>, 128, "q4k_dec_q4k_multi_hw16<128, 2, 1>");
    q4g_check_kernel(&q4k_dec_q4k_multi_hw16_entry<128, 4, 1>, 128, "q4k_dec_q4k_multi_hw16<128, 4, 1>");
    q4g_check_kernel(&q4k_dec_q5k_hw16_entry<64, 1, 1>, 64, "q4k_dec_q5k_hw16<64, 1, 1>");
    q4g_check_kernel(&q4k_dec_q5k_hw16_entry<128, 2, 1>, 128, "q4k_dec_q5k_hw16<128, 2, 1>");
    q4g_check_kernel(&q4k_dec_q5k_hw16_entry<128, 4, 1>, 128, "q4k_dec_q5k_hw16<128, 4, 1>");
    q4g_check_kernel(&q4k_dec_q5k_multi_hw16_entry<64, 1, 1>, 64, "q4k_dec_q5k_multi_hw16<64, 1, 1>");
    q4g_check_kernel(&q4k_dec_q5k_multi_hw16_entry<128, 2, 1>, 128, "q4k_dec_q5k_multi_hw16<128, 2, 1>");
    q4g_check_kernel(&q4k_dec_q5k_multi_hw16_entry<128, 4, 1>, 128, "q4k_dec_q5k_multi_hw16<128, 4, 1>");
#if Q4K_I8G128_IMMA_HOST_ENABLED && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_i8g128_imma_dual_m256_entry<false, false>, 512, "q4k_i8g128_imma_dual_m256<false,false>");
    q4g_check_kernel(&q4k_i8g128_imma_dual_m256_entry<false, true>, 512, "q4k_i8g128_imma_dual_m256<false,true>");
    q4g_check_kernel(&q4k_i8g128_imma_dual_m256_entry<true, false>, 512, "q4k_i8g128_imma_dual_m256<true,false>");
    q4g_check_kernel(&q4k_i8g128_imma_dual_m256_entry<true, true>, 512, "q4k_i8g128_imma_dual_m256<true,true>");
    q4g_check_kernel(&q4k_i8g128_imma_dual_m128_entry<true, false>, 256, "q4k_i8g128_imma_dual_m128<true,false>");
    q4g_check_kernel(&q4k_i8g128_imma_dual_m128_entry<true, true>, 256, "q4k_i8g128_imma_dual_m128<true,true>");
    q4g_check_kernel(&q4k_i8g128_imma_gu_swiglu_q_entry<true>, 512, "q4k_i8g128_imma_gu_swiglu_q<true>");
    q4g_check_kernel(&q4k_i8g128_imma_gu_swiglu_q_entry<false>, 512, "q4k_i8g128_imma_gu_swiglu_q<false>");
    q4g_check_kernel(&q4k_i8g128_imma_dual_m32_entry, 128, "q4k_i8g128_imma_dual_m32");
#endif
#endif
#if Q4K_I8G128_IMMA_HOST_ENABLED
    if (q4g_i8g128_imma_hw_capable()) {
        q4g_check_kernel(&q4k_i8g128_imma_gemm_entry<128, 64, 256>, 256, "q4k_i8g128_imma_gemm<128, 64, 256>");
        q4g_check_kernel(&q4k_i8g128_imma_gemm_entry<64, 128, 256>, 256, "q4k_i8g128_imma_gemm<64, 128, 256>");
        q4g_check_kernel(&q4k_i8g128_imma_gemm_entry<32, 64, 128>, 128, "q4k_i8g128_imma_gemm<32, 64, 128>");
        q4g_check_kernel(&q4k_i8g128_imma_hc_mix4_entry<256, false>, 256, "q4k_i8g128_imma_hc_mix4<256,false>");
        q4g_check_kernel(&q4k_i8g128_imma_hc_mix4_entry<256, true>, 256, "q4k_i8g128_imma_hc_mix4<256,true>");
    }
#endif
}
