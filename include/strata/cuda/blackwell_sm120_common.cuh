// include/strata/cuda/blackwell_sm120_common.cuh - shared NVIDIA Blackwell (sm_120 / sm_120a) PTX & host primitives.
//
// Safe to include from both host C++ and CUDA (.cu) translation units; degrades cleanly to no-ops/fallbacks on HIP or older archs.
// All runtime-activating helpers stay gated behind strata::core::bw_q4_active() (STRATA_BW_Q4=1, OFF by default).
#pragma once

#include "strata/core/bw_q4.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(GGML_USE_HIP)
#include <cuda_runtime.h>
#define STRATA_SM120_HD __host__ __device__ __forceinline__
#define STRATA_SM120_DEV __device__ __forceinline__
#define STRATA_SM120_IS_CUDA 1
#else
#define STRATA_SM120_HD inline
#define STRATA_SM120_DEV inline
#define STRATA_SM120_IS_CUDA 0
#endif

namespace strata::blackwell_sm120 {

using BlackwellSku = strata::core::BlackwellSku;
using Q4Sm120Profile = strata::core::Q4Sm120Profile;
using FusedMoeTileChoice = strata::core::FusedMoeTileChoice;
using strata::core::choose_qwen4_sm120_tile;

// ============================================================================
// 1. IEEE-754 0x4B400000 Fast Exact I2F & 3-prmt.b32 Register Codebook Unpack
// ============================================================================

/// Mathematically bit-exact IEEE-754 int32 -> float conversion for all x in [-4194304, +4194304] ([-2^22, +2^22]).
/// Covers worst-case Qwen4 INT8 m16n8k32 K=256 sums (127 * 127 * 256 = 4,129,024 < 4,194,304) with 0 ULP error,
/// bypassing GeForce Blackwell's quarter-rate I2F.F32.S32 pipe.
STRATA_SM120_HD float i32_to_f32_fast_0x4B400000(int32_t x) {
#if defined(__CUDA_ARCH__) && STRATA_SM120_IS_CUDA
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
#else
    const uint32_t biased = static_cast<uint32_t>(x + 0x4B400000);
    float f = 0.0f;
    std::memcpy(&f, &biased, sizeof(f));
    return f - 12582912.0f;
#endif
}

/// Portable host + CUDA byte-permutation helper (maps to PTX prmt.b32 on device).
STRATA_SM120_HD uint32_t byte_perm_u32(uint32_t a, uint32_t b, uint32_t sel) {
#if defined(__CUDA_ARCH__) && STRATA_SM120_IS_CUDA
    return __byte_perm(a, b, sel);
#else
    uint8_t bytes[8];
    std::memcpy(bytes + 0, &a, 4);
    std::memcpy(bytes + 4, &b, 4);
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const uint32_t idx = (sel >> (4 * i)) & 0x7u;
        out |= static_cast<uint32_t>(bytes[idx]) << (8 * i);
    }
    return out;
#endif
}

/// Branchless 3-prmt.b32 register lookup of 4 packed 4-bit indices (in low nibbles of each byte of idx_bytes_0_to_15)
/// against any 16-byte signed int8 table lut[4] = {t[0..3], t[4..7], t[8..11], t[12..15]} with zero SMEM bank conflicts.
STRATA_SM120_HD uint32_t prmt_lut16_s8x4(uint32_t idx_bytes_0_to_15, const uint32_t lut[4]) {
    const uint32_t sel_lo = ((idx_bytes_0_to_15 & 0x07u) << 0) |
                            (((idx_bytes_0_to_15 >> 8) & 0x07u) << 4) |
                            (((idx_bytes_0_to_15 >> 16) & 0x07u) << 8) |
                            (((idx_bytes_0_to_15 >> 24) & 0x07u) << 12);
    const uint32_t lo8 = byte_perm_u32(lut[0], lut[1], sel_lo);
    const uint32_t hi8 = byte_perm_u32(lut[2], lut[3], sel_lo);
    const uint32_t hi_flag = (idx_bytes_0_to_15 >> 3) & 0x01010101u;
    const uint32_t mux_sel = (0x00u + ((hi_flag & 0xFFu) ? 4u : 0u)) |
                             ((0x01u + (((hi_flag >> 8) & 0xFFu) ? 4u : 0u)) << 4) |
                             ((0x02u + (((hi_flag >> 16) & 0xFFu) ? 4u : 0u)) << 8) |
                             ((0x03u + (((hi_flag >> 24) & 0xFFu) ? 4u : 0u)) << 12);
    return byte_perm_u32(lo8, hi8, mux_sel);
}

// ============================================================================
// 2. Blackwell sm_120 / sm_120a Device PTX Wrappers
// ============================================================================

#if STRATA_SM120_IS_CUDA

/// Compiler-proof PDL pre-wait: ties preloaded chunk-0 weight word to an inline-asm dependency before griddepcontrol.wait
/// so ptxas cannot sink constant weight loads past the barrier.
STRATA_SM120_DEV uint32_t pdl_wait_fenced(uint32_t preloaded_weight_word) {
    uint32_t keep = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("" : "+r"(keep) : "r"(preloaded_weight_word));
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#else
    (void) preloaded_weight_word;
#endif
    return keep;
}

/// Signal dependent PDL kernels that they may begin overlapping constant weight loads.
STRATA_SM120_DEV void pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

/// Streamed 16-byte global weight load with L2 evict-first cache policy so large MoE scans do not thrash pinned L2 state.
STRATA_SM120_DEV uint4 ld_global_evict_first_v4(const void* ptr) {
    uint4 out;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 0))
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(ptr), "l"(policy));
#elif defined(__CUDA_ARCH__)
    out = __ldcs(reinterpret_cast<const uint4*>(ptr));
#else
    std::memcpy(&out, ptr, sizeof(out));
#endif
    return out;
}

/// Native sm_80..sm_120 INT8 Tensor Core m16n8k32 MMA (full-rate on Blackwell).
STRATA_SM120_DEV void sm120_mma_s8_m16n8k32(
    int32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], const int32_t (&c)[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
#else
    (void) a;
    (void) b;
    for (int i = 0; i < 4; ++i) d[i] = c[i];
#endif
}

/// Native Blackwell sm_120a block-scaled NVFP4 mxf4nvf4 m16n8k64 MMA (requires compute_120a / sm_120a).
STRATA_SM120_DEV void sm120a_mma_mxf4nvf4_m16n8k64(
    float (&d)[4],
    const uint32_t (&a_e2m1)[4],
    const uint32_t (&b_e2m1)[2],
    const float (&c)[4],
    uint32_t sfa_ue4m3x4,
    uint32_t sfb_ue4m3x4) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {0, 0}, {%15}, {0, 0};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a_e2m1[0]), "r"(a_e2m1[1]), "r"(a_e2m1[2]), "r"(a_e2m1[3]),
          "r"(b_e2m1[0]), "r"(b_e2m1[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa_ue4m3x4), "r"(sfb_ue4m3x4));
#else
    (void) a_e2m1;
    (void) b_e2m1;
    (void) sfa_ue4m3x4;
    (void) sfb_ue4m3x4;
    for (int i = 0; i < 4; ++i) d[i] = c[i];
#endif
}

/// Host helper: configures Blackwell L2 persistence window (clamped to driver hardware max).
/// No-op returning cudaSuccess when num_bytes == 0, base_ptr == nullptr, or L2 pin unsupported.
inline cudaError_t configure_blackwell_l2_window(
    cudaStream_t stream, void* base_ptr, size_t num_bytes, const Q4Sm120Profile& prof) {
    if (base_ptr == nullptr || num_bytes == 0 || prof.l2_persist_pin_bytes == 0) return cudaSuccess;
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return cudaSuccess;
    int max_persist = 0;
    if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess || max_persist <= 0) {
        return cudaSuccess;
    }
    const size_t pin_cap = std::min(static_cast<size_t>(prof.l2_persist_pin_bytes), static_cast<size_t>(max_persist));
    const size_t pin_bytes = std::min(num_bytes, pin_cap);
    cudaError_t err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, pin_bytes);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return err;
    }
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = base_ptr;
    attr.accessPolicyWindow.num_bytes = pin_bytes;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    err = cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    if (err != cudaSuccess) (void) cudaGetLastError();
    return err;
}

/// Guarded host helper: applies Blackwell L2 persistence only when STRATA_BW_Q4=1 on a proven sm_120 device
/// and STRATA_BW_Q4_L2 is not explicitly disabled (=0).
inline void maybe_configure_blackwell_l2_window(cudaStream_t stream, void* base_ptr, size_t num_bytes) {
    if (!strata::core::bw_q4_active()) return;
    if (!strata::core::bw_q4_sub_enabled("STRATA_BW_Q4_L2", true)) return;
    const Q4Sm120Profile prof = strata::core::bw_q4_current_profile();
    (void) configure_blackwell_l2_window(stream, base_ptr, num_bytes, prof);
}

#endif  // STRATA_SM120_IS_CUDA

}  // namespace strata::blackwell_sm120
