// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/backend-table.md
//
// gpu/q4g_gemm_tc.cu - CUDA entry points and launchers for FP22 (hi+lo F16 split) WMMA Tensor Core GEMM and prompt
// hyper-connection stream mixer (gpu/q4k_gemm_tc.h).

#include "q4k_gemm_tc.h"
#include "q4k_hc.h"
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
#    include "q4g_ctx.h"
#    if defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
#        include "q4g_sm120a.cuh"
#    endif
#endif

#include <atomic>
#include <string>

namespace {

template <int NT, bool SPLIT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_tc_x_entry(const q4a_tc_x a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_x_to_f16<NT, SPLIT>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE, bool SPLIT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_tc_w_entry(const q4a_tc_w a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_w_to_f16<NT, TYPE, SPLIT>(q4_item(), lds, a);
}

template <int NT, uint32_t TYPE, bool SPLIT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_tc_w256_entry(const q4a_tc_w a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_w_k256_n256<NT, TYPE, SPLIT>(q4_item(), lds, a);
}

template <int BM, int BN> __global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_hgemm_fp22_entry(const q4a_tc_gemm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hgemm_fp22<BM, BN>(q4_item(), lds, a);
}

template <int BM, int BN> __global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_hgemm_x22_entry(const q4a_tc_gemm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hgemm_x22<BM, BN>(q4_item(), lds, a);
}

template <int BM, int BN> __global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_hgemm_entry(const q4a_tc_gemm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hgemm<BM, BN>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
__global__ void Q4_LAUNCH_BOUNDS(512) q4k_tc_ampere_fp22_entry(const q4a_tc_gemm a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_ampere_fp22(q4_item(), reinterpret_cast<uint16_t *>(lds), a);
#endif
}

__global__ void Q4_LAUNCH_BOUNDS(512) q4k_tc_hc_down_entry(const q4a_tc_gemm a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hc_down(q4_item(), reinterpret_cast<uint16_t *>(lds), a);
#endif
}

__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_mix4_entry(const q4a_tc_gemm a, const float * xn, int ldx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_ampere<128, 64, true>(q4_item(), lds, a, xn, ldx);
#endif
}
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_hgemm_fp22_db_entry(const q4a_tc_gemm a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hgemm_fp22_db(q4_item(), lds, a);
#else
    (void) a;
#endif
}

__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_mix4_wmma_entry(const q4a_tc_gemm a, const float * xn, int ldx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_mix4_wmma(q4_item(), lds, a, xn, ldx);
#else
    (void) a;
    (void) xn;
    (void) ldx;
#endif
}

template <int BM, int BN, bool IS_I8 = false, int NT = Q4_TC_NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4k_tc_hgemm_v70_bf16_entry(const q4a_tc_gemm a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hgemm_v70_bf16<BM, BN, IS_I8, NT>(q4_item(), lds, a);
#else
    (void) a;
#endif
}

template <bool IS_I8 = false>
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_mix4_v70_bf16_entry(const q4a_tc_gemm a, const float * xn, int ldx) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_mix4_v70_bf16<IS_I8>(q4_item(), lds, a, xn, ldx);
#else
    (void) a;
    (void) xn;
    (void) ldx;
#endif
}

template <bool IS_I8 = false, int BN = 64>
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_hc_down_v70_bf16_entry(
    const q4a_mm a0, const q4a_mm a1, const uint16_t * x16, const float * inv_cs, int32_t ldk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700 && __CUDA_ARCH__ < 750
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hc_down_v70_bf16<IS_I8, BN>(q4_item(), lds, a0, a1, x16, inv_cs, ldk);
#else
    (void) a0;
    (void) a1;
    (void) x16;
    (void) inv_cs;
    (void) ldk;
#endif
}

bool q4g_tc_ampere_supported() {
    static q4g_cuda_cap_cache c_mix4;
    static q4g_cuda_cap_cache c_128_128;
    static q4g_cuda_cap_cache c_128_64;
    static q4g_cuda_cap_cache c_64_128;
    static q4g_cuda_cap_cache c_64_64;
    const uint64_t            gen = q4g_peer_context_generation();
    return c_mix4.query(&q4k_tc_mix4_entry, 80, q4k_tc_ampere_lds<128, 64>(), gen) &&
           c_128_128.query(&q4k_tc_hgemm_entry<128, 128>, 80, q4k_tc_ampere_lds<128, 128>(), gen) &&
           c_128_64.query(&q4k_tc_hgemm_entry<128, 64>, 80, q4k_tc_ampere_lds<128, 64>(), gen) &&
           c_64_128.query(&q4k_tc_hgemm_entry<64, 128>, 80, q4k_tc_ampere_lds<64, 128>(), gen) &&
           c_64_64.query(&q4k_tc_hgemm_entry<64, 64>, 80, q4k_tc_ampere_lds<64, 64>(), gen);
}

bool q4g_tc_ampere_fp22_ready() {
    static q4g_cuda_cap_cache c;
    constexpr size_t sm_amp = 2 * 4 * 128 * 16 * sizeof(uint16_t);
    return c.query(&q4k_tc_ampere_fp22_entry, 80, sm_amp, q4g_peer_context_generation());
}

bool q4g_tc_fp22_db_ready() {
    static q4g_cuda_cap_cache c;
    constexpr size_t sm_db = 2u * 4u * 128u * (size_t) Q4_TC_STR * sizeof(uint16_t);
    return c.query(&q4k_tc_hgemm_fp22_db_entry, 70, sm_db, q4g_peer_context_generation());
}
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_mix4_amd_entry(const q4a_tc_gemm a, const float * xn, int ldx) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_mix4_amd(q4_item(), lds, a, xn, ldx);
}

__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_x_bf16_entry(const q4a_tc_x a) {
    q4k_tc_x_bf16<Q4_TC_NT>(q4_item(), a);
}

template <uint32_t WTYPE>
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_w_bf16_entry(const q4a_tc_w a) {
    q4k_tc_w_bf16<Q4_TC_NT, WTYPE>(q4_item(), a);
}

template <int BM, int BN, uint32_t WTYPE>
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_hgemm_hip_bf16_entry(const q4a_tc_gemm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hgemm_hip_bf16<BM, BN, WTYPE>(q4_item(), lds, a);
}

template <int BM, int BN, uint32_t WTYPE>
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_hgemm_hip_f16_entry(const q4a_tc_gemm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hgemm_hip_f16<BM, BN, WTYPE>(q4_item(), lds, a);
}


template <uint32_t WTYPE>
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_mix4_hip_bf16_entry(const q4a_tc_gemm a, const float * xn, int ldx) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_mix4_hip_bf16<WTYPE, false, false>(q4_item(), lds, a, xn, ldx);
}

template <uint32_t WTYPE, bool BF16_XN>
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT)
    q4k_tc_mix4_hip_bf16_direct_entry(const q4a_tc_gemm a, const void * xn_ptr, int ldx) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_mix4_hip_bf16<WTYPE, true, BF16_XN>(q4_item(), lds, a, xn_ptr, ldx);
}

template <uint32_t WTYPE>
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT) q4k_tc_hc_down_hip_bf16_entry(
    const q4a_mm a0, const q4a_mm a1, const uint16_t * x16, int32_t ldk) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hc_down_hip_bf16<WTYPE>(q4_item(), lds, a0, a1, x16, ldk);
}

template <int BM, int BN>
__global__ void Q4_LAUNCH_BOUNDS(Q4_TC_NT)
    q4k_tc_hgemm_hip_i8g128_entry(const q4a_tc_gemm a, const uint8_t * xq, uint64_t xq_rb) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hgemm_hip_i8g128<BM, BN>(q4_item(), lds, a, xq, xq_rb);
}
#endif

template <int NT> __global__ void Q4_LAUNCH_BOUNDS(NT) q4k_tc_hcmix_entry(const q4a_tc_hcmix a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_tc_hc_mix_gate<NT>(q4_item(), lds, a);
}

template <bool SPLIT> void q4g_tc_dequant_w(q4g_stream_t s, const q4a_tc_w & wa) {
    const size_t sm = 16 * sizeof(float);
    if (wa.w.n_in == 256) {
        if (wa.w.type == q4::T_Q4_K) {
            auto * k = &q4k_tc_w256_entry<Q4_TC_NT, q4::T_Q4_K, SPLIT>;
            Q4_LAUNCH(k, dim3((unsigned) ((wa.n_rows + 7) / 8), 1u, 1u), dim3((unsigned) Q4_TC_NT), sm, s, wa);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (wa.w.type == q4::T_Q5_K) {
            auto * k = &q4k_tc_w256_entry<Q4_TC_NT, q4::T_Q5_K, SPLIT>;
            Q4_LAUNCH(k, dim3((unsigned) ((wa.n_rows + 7) / 8), 1u, 1u), dim3((unsigned) Q4_TC_NT), sm, s, wa);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
        if (wa.w.type == q4::T_Q6_K) {
            auto * k = &q4k_tc_w256_entry<Q4_TC_NT, q4::T_Q6_K, SPLIT>;
            Q4_LAUNCH(k, dim3((unsigned) ((wa.n_rows + 7) / 8), 1u, 1u), dim3((unsigned) Q4_TC_NT), sm, s, wa);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
    }
    void (*k)(const q4a_tc_w) = nullptr;
    switch (wa.w.type) {
#define Q4_CASE(T)                                          \
    case q4::T_##T:                                         \
        k = &q4k_tc_w_entry<Q4_TC_NT, q4::T_##T, SPLIT>;    \
        break;
        Q4_WTYPES(Q4_CASE)
#undef Q4_CASE
        case q4::T_I8G128:
            k = &q4k_tc_w_entry<Q4_TC_NT, q4::T_I8G128, SPLIT>;
            break;
        default:
            throw q4::error("q4g_gemm_tc: no decoder for type " + std::to_string(wa.w.type));
    }
    Q4_LAUNCH(k, dim3((unsigned) wa.n_rows, 1u, 1u), dim3((unsigned) Q4_TC_NT), sm, s, wa);
    Q4G_CHECK(Q4G(GetLastError)());
}

bool q4g_tc_w_exact_f16(uint32_t t) {
    return t == q4::T_F16;
}

struct q4g_tc_tile {
    int bm;
    int bn;
};

int q4g_tc_tile_count(int m, int n, int bm, int bn) {
    return ((m + bm - 1) / bm) * ((n + bn - 1) / bn);
}

// Unit-count-adaptive tile selection when scaling is enabled: keep 128x128 when it fills the device,
// otherwise step down to 128x64 / 64x128 / 64x64 so medium shapes (e.g. 2048x512, 1024x2048) saturate >80 SMs.
q4g_tc_tile q4g_tc_pick_tile(int m, int n, int n_cu, bool allow_128x128) {
    if (allow_128x128 && m >= 128 && n >= 128 && q4g_tc_tile_count(m, n, 128, 128) >= n_cu) {
        return {128, 128};
    }
    if (m >= 128 && n >= 128) {
        const int t_128_64 = q4g_tc_tile_count(m, n, 128, 64);
        const int t_64_128 = q4g_tc_tile_count(m, n, 64, 128);
        if (m >= n && t_128_64 >= n_cu) {
            return {128, 64};
        }
        if (n > m && t_64_128 >= n_cu) {
            return {64, 128};
        }
        if (t_128_64 >= n_cu) {
            return {128, 64};
        }
        if (t_64_128 >= n_cu) {
            return {64, 128};
        }
        return {64, 64};
    }
    if (m >= 128) {
        return q4g_tc_tile_count(m, n, 128, 64) >= n_cu ? q4g_tc_tile{128, 64} : q4g_tc_tile{64, 64};
    }
    if (n >= 128) {
        return q4g_tc_tile_count(m, n, 64, 128) >= n_cu ? q4g_tc_tile{64, 128} : q4g_tc_tile{64, 64};
    }
    return {64, 64};
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
void q4g_tc_launch_hgemm_v70_bf16(q4g_stream_t s, const q4a_tc_gemm & g, int n_cu) {
    const int  eff_cu = n_cu > 0 ? n_cu : 32;
    const bool is_i8  = (g.mm.w.type == q4::T_I8G128);
    // Narrow shapes: split along BN (keeping BM wide so x16 HBM traffic is not doubled) to saturate eff_cu SMs.
    if (g.n_rows <= 32 && q4g_tc_tile_count(g.n_rows, g.mm.T, 64, 64) < eff_cu) {
        auto *       k  = is_i8 ? &q4k_tc_hgemm_v70_bf16_entry<32, 16, true, 64>
                                : &q4k_tc_hgemm_v70_bf16_entry<32, 16, false, 64>;
        const size_t sm = q4k_tc_v70_hgemm_bf16_lds<32, 16>();
        const dim3   gr((unsigned) ((g.n_rows + 31) / 32), (unsigned) ((g.mm.T + 15) / 16), 1u);
        Q4_LAUNCH(k, gr, dim3(64u), sm, s, g);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    if (g.n_rows <= 128 && q4g_tc_tile_count(g.n_rows, g.mm.T, 64, 64) < eff_cu) {
        auto *       k  = is_i8 ? &q4k_tc_hgemm_v70_bf16_entry<64, 32, true> : &q4k_tc_hgemm_v70_bf16_entry<64, 32, false>;
        const size_t sm = q4k_tc_v70_hgemm_bf16_lds<64, 32>();
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 31) / 32), 1u);
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
    const q4g_tc_tile tile = q4g_tc_pick_tile(g.n_rows, g.mm.T, eff_cu, true);
    if (tile.bm == 128 && tile.bn == 128) {
        auto *       k  = is_i8 ? &q4k_tc_hgemm_v70_bf16_entry<128, 128, true> : &q4k_tc_hgemm_v70_bf16_entry<128, 128, false>;
        const size_t sm = q4k_tc_v70_hgemm_bf16_lds<128, 128>();
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 127) / 128), 1u);
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 128 && tile.bn == 64) {
        auto *       k  = is_i8 ? &q4k_tc_hgemm_v70_bf16_entry<128, 64, true> : &q4k_tc_hgemm_v70_bf16_entry<128, 64, false>;
        const size_t sm = q4k_tc_v70_hgemm_bf16_lds<128, 64>();
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 63) / 64), 1u);
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 64 && tile.bn == 128) {
        auto *       k  = is_i8 ? &q4k_tc_hgemm_v70_bf16_entry<64, 128, true> : &q4k_tc_hgemm_v70_bf16_entry<64, 128, false>;
        const size_t sm = q4k_tc_v70_hgemm_bf16_lds<64, 128>();
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 127) / 128), 1u);
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else {
        auto *       k  = is_i8 ? &q4k_tc_hgemm_v70_bf16_entry<64, 64, true> : &q4k_tc_hgemm_v70_bf16_entry<64, 64, false>;
        const size_t sm = q4k_tc_v70_hgemm_bf16_lds<64, 64>();
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 63) / 64), 1u);
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

int32_t q4g_tc_swizzle_for_caps(const q4_gpu_caps * caps, bool kernels2 = false) {
    const size_t cache = caps != nullptr ? caps->cache_bytes() : 0u;
    const bool   allow = caps != nullptr &&
                         (caps->scale_enabled || kernels2 ||
                          (caps->scale_mode != q4_gpu_scale_mode::off && caps->large_cache()));
    if (!allow || cache == 0u) {
        return 0;  // keep v1.2.6 backend default swizzle
    }
    if (cache >= (48ULL << 20)) {
        return 16;  // >= 48 MiB LLC / L2
    }
    if (cache >= (16ULL << 20)) {
        return 8;   // 16-48 MiB LLC / L2 (e.g. A100 / 36-SM sm_120 32 MiB L2 / Arc)
    }
    return 4;       // < 16 MiB LLC / L2 (e.g. V100 / sm_86 6 MiB L2)
}

void q4g_tc_launch_hgemm_fp22(q4g_stream_t s, const q4a_tc_gemm & g, int scale_n_cu) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    constexpr size_t sm_amp = 2 * 4 * 128 * 16 * sizeof(uint16_t);
    const bool       amp_ok =
        scale_n_cu > 0
            ? (g.n_rows >= 128 && g.mm.T >= 128 && q4g_tc_tile_count(g.n_rows, g.mm.T, 128, 128) >= scale_n_cu)
            : (g.n_rows >= 2048 && g.mm.T >= 128);
    if (amp_ok && q4g_tc_ampere_fp22_ready()) {
        const dim3 grid((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 127) / 128));
        Q4_LAUNCH((&q4k_tc_ampere_fp22_entry), grid, dim3(512), sm_amp, s, g);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
#if defined(Q4_GPU_HIP)
    constexpr bool allow_128 = false;
#else
    constexpr bool allow_128 = true;
#endif
    q4g_tc_tile tile{64, 64};
    if (scale_n_cu > 0) {
        tile = q4g_tc_pick_tile(g.n_rows, g.mm.T, scale_n_cu, allow_128);
    } else if (allow_128 && g.n_rows >= 128 && g.mm.T >= 128) {
        tile = {128, 128};
    } else if (g.n_rows >= 128) {
        tile = {128, 64};
    } else if (g.mm.T >= 128) {
        tile = {64, 128};
    }

    if (tile.bm == 128 && tile.bn == 128) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const dim3       gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 127) / 128), 1u);
        constexpr size_t sm_db = 2u * 4u * 128u * (size_t) Q4_TC_STR * sizeof(uint16_t);
        if (q4g_tc_fp22_db_ready()) {
            Q4_LAUNCH((&q4k_tc_hgemm_fp22_db_entry), gr, dim3((unsigned) Q4_TC_NT), sm_db, s, g);
        } else {
            auto *       k  = &q4k_tc_hgemm_fp22_entry<128, 128>;
            const size_t sm = q4k_tc_hgemm_lds<128, 128>();
            Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
        }
#else
        auto *       k = &q4k_tc_hgemm_fp22_entry<128, 128>;
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_lds<128, 128>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
#endif
    } else if (tile.bm == 128 && tile.bn == 64) {
        auto *       k = &q4k_tc_hgemm_fp22_entry<128, 64>;
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_lds<128, 64>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 64 && tile.bn == 128) {
        auto *       k = &q4k_tc_hgemm_fp22_entry<64, 128>;
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_lds<64, 128>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else {
        auto *       k = &q4k_tc_hgemm_fp22_entry<64, 64>;
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_lds<64, 64>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_tc_launch_hgemm(q4g_stream_t s, const q4a_tc_gemm & g, int scale_n_cu) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const bool ampere = q4g_tc_ampere_supported();
#endif
    q4g_tc_tile tile{64, 64};
    if (scale_n_cu > 0) {
        tile = q4g_tc_pick_tile(g.n_rows, g.mm.T, scale_n_cu, true);
    } else {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (g.n_rows <= 512 && ampere) {
            tile = {64, 64};
        } else
#endif
        if (g.n_rows >= 128 && g.mm.T >= 128) {
            tile = {128, 128};
        } else if (g.n_rows >= 128) {
            tile = {128, 64};
        } else if (g.mm.T >= 128) {
            tile = {64, 128};
        }
    }

    if (tile.bm == 128 && tile.bn == 128) {
        auto *     k = &q4k_tc_hgemm_entry<128, 128>;
        const dim3 gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 127) / 128), 1u);
#if defined(Q4_GPU_HIP)
        const size_t sm = q4k_tc_hgemm_amd_lds<128, 128>();
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const size_t sm = ampere ? q4k_tc_ampere_lds<128, 128>() : q4k_tc_hgemm_lds<128, 128>();
#else
        const size_t sm = q4k_tc_hgemm_lds<128, 128>();
#endif
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 128 && tile.bn == 64) {
        auto *     k = &q4k_tc_hgemm_entry<128, 64>;
        const dim3 gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 63) / 64), 1u);
#if defined(Q4_GPU_HIP)
        const size_t sm = q4k_tc_hgemm_amd_lds<128, 64>();
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const size_t sm = ampere ? q4k_tc_ampere_lds<128, 64>() : q4k_tc_hgemm_lds<128, 64>();
#else
        const size_t sm = q4k_tc_hgemm_lds<128, 64>();
#endif
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 64 && tile.bn == 128) {
        auto *     k = &q4k_tc_hgemm_entry<64, 128>;
        const dim3 gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 127) / 128), 1u);
#if defined(Q4_GPU_HIP)
        const size_t sm = q4k_tc_hgemm_amd_lds<64, 128>();
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const size_t sm = ampere ? q4k_tc_ampere_lds<64, 128>() : q4k_tc_hgemm_lds<64, 128>();
#else
        const size_t sm = q4k_tc_hgemm_lds<64, 128>();
#endif
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else {
        auto *     k = &q4k_tc_hgemm_entry<64, 64>;
        const dim3 gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 63) / 64), 1u);
#if defined(Q4_GPU_HIP)
        const size_t sm = q4k_tc_hgemm_amd_lds<64, 64>();
#elif defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const size_t sm = ampere ? q4k_tc_ampere_lds<64, 64>() : q4k_tc_hgemm_lds<64, 64>();
#else
        const size_t sm = q4k_tc_hgemm_lds<64, 64>();
#endif
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_tc_launch_hgemm_x22(q4g_stream_t s, const q4a_tc_gemm & g, int scale_n_cu) {
#if defined(Q4_GPU_HIP)
    constexpr bool allow_128 = false;
#else
    constexpr bool allow_128 = true;
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (scale_n_cu > 0 && g.n_rows <= 64 && q4g_tc_tile_count(g.n_rows, g.mm.T, 64, 64) < scale_n_cu) {
        auto *       k = &q4k_tc_hgemm_x22_entry<64, 32>;
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 31) / 32), 1u);
        const size_t sm = q4k_tc_hgemm_x22_lds<64, 32>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
    q4g_tc_tile tile{64, 64};
    if (scale_n_cu > 0) {
        tile = q4g_tc_pick_tile(g.n_rows, g.mm.T, scale_n_cu, allow_128);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (tile.bm == 64 && tile.bn == 128 && q4g_tc_tile_count(g.n_rows, g.mm.T, 64, 128) < 2 * scale_n_cu) {
            tile = {64, 64};
        }
#endif
    } else if (allow_128 && g.n_rows >= 128 && g.mm.T >= 128) {
        tile = {128, 128};
    } else if (g.n_rows >= 128) {
        tile = {128, 64};
    } else if (g.mm.T >= 128) {
        tile = {64, 128};
    }

    if (tile.bm == 128 && tile.bn == 128) {
        auto *       k = &q4k_tc_hgemm_x22_entry<128, 128>;
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_x22_lds<128, 128>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 128 && tile.bn == 64) {
        auto *       k = &q4k_tc_hgemm_x22_entry<128, 64>;
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_x22_lds<128, 64>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 64 && tile.bn == 128) {
        auto *       k = &q4k_tc_hgemm_x22_entry<64, 128>;
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_x22_lds<64, 128>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else {
        auto *       k = &q4k_tc_hgemm_x22_entry<64, 64>;
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_x22_lds<64, 64>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_tc_dequant_w_bf16(q4g_stream_t s, const q4a_tc_w & wa) {
    const int64_t tot_blk = (int64_t) wa.n_rows * (int64_t) (wa.w.n_in >> 5);
    const unsigned gx     = (unsigned) ((tot_blk + (Q4_TC_NT >> 2) - 1) / (Q4_TC_NT >> 2));
    void (*k)(const q4a_tc_w) = nullptr;
    switch (wa.w.type) {
        case q4::T_Q8_0: k = &q4k_tc_w_bf16_entry<q4::T_Q8_0>; break;
        case q4::T_Q4_K: k = &q4k_tc_w_bf16_entry<q4::T_Q4_K>; break;
        case q4::T_Q5_K: k = &q4k_tc_w_bf16_entry<q4::T_Q5_K>; break;
        case q4::T_Q6_K: k = &q4k_tc_w_bf16_entry<q4::T_Q6_K>; break;
        default: return;
    }
    Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3((unsigned) Q4_TC_NT), 0u, s, wa);
    Q4G_CHECK(Q4G(GetLastError)());
}

template <uint32_t WTYPE>
void q4g_tc_launch_hgemm_hip_bf16_t(q4g_stream_t s, const q4a_tc_gemm & g, int n_cu) {
    q4g_tc_tile tile{64, 64};
    if (n_cu > 0) {
        tile = q4g_tc_pick_tile(g.n_rows, g.mm.T, n_cu, true);
    } else if (g.n_rows >= 128 && g.mm.T >= 128) {
        tile = {128, 128};
    } else if (g.n_rows >= 128) {
        tile = {128, 64};
    } else if (g.mm.T >= 128) {
        tile = {64, 128};
    }
    if (tile.bm == 128 && tile.bn == 128) {
        auto *       k  = &q4k_tc_hgemm_hip_bf16_entry<128, 128, WTYPE>;
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_amd_lds<128, 128>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 128 && tile.bn == 64) {
        auto *       k  = &q4k_tc_hgemm_hip_bf16_entry<128, 64, WTYPE>;
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_amd_lds<128, 64>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 64 && tile.bn == 128) {
        auto *       k  = &q4k_tc_hgemm_hip_bf16_entry<64, 128, WTYPE>;
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_amd_lds<64, 128>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else {
        auto *       k  = &q4k_tc_hgemm_hip_bf16_entry<64, 64, WTYPE>;
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_amd_lds<64, 64>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

template <uint32_t WTYPE>
void q4g_tc_launch_hgemm_hip_f16_t(q4g_stream_t s, const q4a_tc_gemm & g, int n_cu) {
    q4g_tc_tile tile{64, 64};
    if (n_cu > 0) {
        tile = q4g_tc_pick_tile(g.n_rows, g.mm.T, n_cu, true);
    } else if (g.n_rows >= 128 && g.mm.T >= 128) {
        tile = {128, 128};
    } else if (g.n_rows >= 128) {
        tile = {128, 64};
    } else if (g.mm.T >= 128) {
        tile = {64, 128};
    }
    if (tile.bm == 128 && tile.bn == 128) {
        auto *       k  = &q4k_tc_hgemm_hip_f16_entry<128, 128, WTYPE>;
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_amd_lds<128, 128>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 128 && tile.bn == 64) {
        auto *       k  = &q4k_tc_hgemm_hip_f16_entry<128, 64, WTYPE>;
        const dim3   gr((unsigned) ((g.n_rows + 127) / 128), (unsigned) ((g.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_amd_lds<128, 64>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else if (tile.bm == 64 && tile.bn == 128) {
        auto *       k  = &q4k_tc_hgemm_hip_f16_entry<64, 128, WTYPE>;
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_amd_lds<64, 128>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    } else {
        auto *       k  = &q4k_tc_hgemm_hip_f16_entry<64, 64, WTYPE>;
        const dim3   gr((unsigned) ((g.n_rows + 63) / 64), (unsigned) ((g.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_amd_lds<64, 64>();
        Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, g);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

bool q4g_tc_hip_f16_direct_ok(const q4a_mm & a) {
    const q4_wdesc & w = a.w;
    if (a.cols != nullptr || a.tiles != nullptr || w.data == nullptr || w.experts != nullptr || w.n_in < 64 ||
        w.n_out < 64 || (w.n_in & 63) != 0) {
        return false;
    }
    switch (w.type) {
        case q4::T_Q6_K:
        case q4::T_Q4_K:
        case q4::T_Q5_K:
            return (w.n_in & 255) == 0;
        case q4::T_Q8_0:
        case q4::T_F16:
        case q4::T_F32:
            return true;
        default:
            return false;
    }
}
#endif

}  // namespace

bool q4g_tc_v70_bf16_capable() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) {
        return false;
    }
    static std::atomic<int> cache[64];
    if (dev < 64) {
        const int v = cache[dev].load(std::memory_order_acquire);
        if (v != 0) {
            return v == 2;
        }
    }
    const q4g_device_info di = q4g_query_device(dev);
    auto check_hmma884 = [&](const void * fn, size_t sm) {
        return q4g_cuda_kernel_capable_range_dev(dev, fn, 70, 75, sm);
    };
    const bool ok =
        di.caps.has_hmma884 &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<128, 128, false>, q4k_tc_v70_hgemm_bf16_lds<128, 128>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<128, 64, false>, q4k_tc_v70_hgemm_bf16_lds<128, 64>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 128, false>, q4k_tc_v70_hgemm_bf16_lds<64, 128>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 64, false>, q4k_tc_v70_hgemm_bf16_lds<64, 64>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 32, false>, q4k_tc_v70_hgemm_bf16_lds<64, 32>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<32, 16, false, 64>, q4k_tc_v70_hgemm_bf16_lds<32, 16>()) &&
        check_hmma884((const void *) &q4k_tc_mix4_v70_bf16_entry<false>, q4k_tc_v70_mix4_bf16_lds()) &&
        check_hmma884((const void *) &q4k_tc_hc_down_v70_bf16_entry<false, 64>, q4k_tc_v70_hc_down_bf16_lds<64>()) &&
        check_hmma884((const void *) &q4k_tc_hc_down_v70_bf16_entry<false, 32>, q4k_tc_v70_hc_down_bf16_lds<32>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<128, 128, true>, q4k_tc_v70_hgemm_bf16_lds<128, 128>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<128, 64, true>, q4k_tc_v70_hgemm_bf16_lds<128, 64>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 128, true>, q4k_tc_v70_hgemm_bf16_lds<64, 128>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 64, true>, q4k_tc_v70_hgemm_bf16_lds<64, 64>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 32, true>, q4k_tc_v70_hgemm_bf16_lds<64, 32>()) &&
        check_hmma884((const void *) &q4k_tc_hgemm_v70_bf16_entry<32, 16, true, 64>, q4k_tc_v70_hgemm_bf16_lds<32, 16>()) &&
        check_hmma884((const void *) &q4k_tc_mix4_v70_bf16_entry<true>, q4k_tc_v70_mix4_bf16_lds()) &&
        check_hmma884((const void *) &q4k_tc_hc_down_v70_bf16_entry<true, 64>, q4k_tc_v70_hc_down_bf16_lds<64>()) &&
        check_hmma884((const void *) &q4k_tc_hc_down_v70_bf16_entry<true, 32>, q4k_tc_v70_hc_down_bf16_lds<32>());
    if (dev < 64) {
        cache[dev].store(ok ? 2 : 1, std::memory_order_release);
    }
    return ok;
#else
    return false;
#endif
}

bool q4g_tc_bf16_direct_ok(const q4_wdesc & w) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (w.type == q4::T_BF16) {
        return w.data != nullptr && w.n_in > 0 && (w.n_in % 32) == 0 &&
               ((uintptr_t) w.data & 15u) == 0u && (w.row_bytes & 15u) == 0u;
    }
    if (w.type == q4::T_I8G128) {
        return w.data != nullptr && w.n_in > 0 && (w.n_in % 128) == 0 &&
               ((uintptr_t) w.data & 7u) == 0u && (w.row_bytes & 7u) == 0u;
    }
    return false;
#else
    (void) w;
    return false;
#endif
}

bool q4g_tc_hip_bf16_direct_ok(const q4_wdesc & w) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (w.data == nullptr || w.experts != nullptr || w.n_in <= 0) {
        return false;
    }
    if (w.type == q4::T_BF16) {
        return ((uintptr_t) w.data & 15u) == 0u && (w.row_bytes & 15u) == 0u && (w.n_in & 63) == 0 &&
               w.row_bytes == (uint64_t) w.n_in * 2u;
    }
    if (w.type == q4::T_I8G128) {
        return ((uintptr_t) w.data & 15u) == 0u && (w.row_bytes & 15u) == 0u && (w.n_in & 127) == 0 &&
               w.row_bytes == q4_i8g128_row_bytes(w.n_in);
    }
    if (w.type == q4::T_Q8_0) {
        return (w.n_in & 63) == 0 && w.row_bytes == (uint64_t) (w.n_in >> 5) * 34u;
    }
    if (w.type == q4::T_Q4_K) {
        return (w.n_in & 255) == 0 && w.row_bytes == (uint64_t) (w.n_in >> 8) * 144u;
    }
    if (w.type == q4::T_Q5_K) {
        return (w.n_in & 255) == 0 && w.row_bytes == (uint64_t) (w.n_in >> 8) * 176u;
    }
    if (w.type == q4::T_Q6_K) {
        return (w.n_in & 255) == 0 && w.row_bytes == (uint64_t) (w.n_in >> 8) * 210u;
    }
    return false;
#else
    (void) w;
    return false;
#endif
}

bool q4g_gemm_tc_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static q4g_cuda_cap_cache c;
    return c.query(&q4k_tc_hgemm_fp22_entry<128, 64>, 70, 0u, q4g_peer_context_generation());
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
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
    return false;
#endif
}

void q4g_gemm_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b, bool reuse_x, bool fp22,
                 const q4_gpu_caps * caps, bool kernels2) {
    if (a.T <= 0 || a.w.n_out == 0) {
        return;
    }
    q4a_check_gemm(a, "gemm_tc");
    const int     scale_n_cu = caps != nullptr ? caps->tc_tile_n_cu() : 0;
    const int32_t swz        = q4g_tc_swizzle_for_caps(caps, kernels2);
    const int32_t ldk = q4k_tc_ldk(a.w.n_in);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU) && defined(Q4_HAS_SM120A) && Q4_HAS_SM120A
    if (!fp22 && !reuse_x && a.w.type == q4::T_NVFP4 && (a.w.n_in % 64) == 0 && a.w.data != nullptr &&
        a.cols == nullptr && a.tiles == nullptr &&
        (a.epi == q4_epi_none || a.epi == q4_epi_scale || a.epi == q4_epi_col || a.epi == q4_epi_scale_silu_lo) &&
        !q4g_sm120a::disabled_env() &&
        caps != nullptr && caps->cc >= 120 && q4g_sm120a::binary_ready(caps->cc_major, caps->cc_minor)) {
        const uint64_t need_b = q4g_sm120a::nvfp4_act_bytes(a.T, a.w.n_in, true);
        if (b.x16 != nullptr && b.cap_x16 * sizeof(uint16_t) >= need_b) {
            uint8_t * const scratch = reinterpret_cast<uint8_t *>(b.x16);
            q4g_sm120a::launch_quant_f32_to_nvfp4(a.x, a.ldx, a.T, a.w.n_in, scratch, true, s);
            Q4G_CHECK(Q4G(GetLastError)());
            q4g_sm120a::launch_dense_nvfp4_mxf4nvf4(a, scratch, a.T, true, s);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
    }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if ((kernels2 || a.w.type == q4::T_BF16) && !fp22 && q4g_tc_hip_bf16_direct_ok(a.w) && q4g_gemm_tc_supported()) {
        if (!reuse_x) {
            q4a_tc_x xa{};
            xa.x      = a.x;
            xa.ldx    = a.ldx;
            xa.n_in   = a.w.n_in;
            xa.ldk    = ldk;
            xa.T      = a.T;
            xa.x16    = b.x16;
            xa.x16_lo = nullptr;
            xa.inv_cs = nullptr;
            Q4_LAUNCH((&q4k_tc_x_bf16_entry), dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) Q4_TC_NT), 0u, s, xa);
            Q4G_CHECK(Q4G(GetLastError)());
        }
        q4a_tc_gemm ga{};
        ga.mm      = a;
        ga.w16     = nullptr;
        ga.w16_lo  = nullptr;
        ga.x16     = b.x16;
        ga.x16_lo  = nullptr;
        ga.inv_wr  = nullptr;
        ga.inv_cs  = nullptr;
        ga.row_off = 0;
        ga.n_rows  = a.w.n_out;
        ga.ldk     = ldk;
        ga.is_f8   = 0;
        ga.swz     = swz;
        const int  eff_cu    = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 0;
        const bool is_quant  = (a.w.type == q4::T_Q8_0 || a.w.type == q4::T_Q4_K || a.w.type == q4::T_Q5_K ||
                                a.w.type == q4::T_Q6_K);
        // For T > 512 (many token tiles reusing each weight row), 1-pass vectorized Q->BF16 into MALL-resident w16
        // avoids 16-32x redundant dequant VALU inside the GEMM K-loop and unlocks the 128x256 BF16 tile.
        if (is_quant && a.T > 512 && b.w16 != nullptr && b.cap_w16 >= (uint64_t) ldk * 128u) {
            int64_t strip = (int64_t) (b.cap_w16 / (uint64_t) ldk);
            strip         = (strip / 128) * 128;
            if (strip < 128) {
                strip = a.w.n_out;
            }
            for (int32_t r0 = 0; r0 < a.w.n_out; r0 += (int32_t) strip) {
                const int32_t nr = (a.w.n_out - r0 < strip) ? (a.w.n_out - r0) : (int32_t) strip;
                q4a_tc_w      wa{};
                wa.w       = a.w;
                wa.row_off = r0;
                wa.n_rows  = nr;
                wa.ldk     = ldk;
                wa.w16     = b.w16;
                q4g_tc_dequant_w_bf16(s, wa);
                ga.w16     = b.w16;
                ga.row_off = r0;
                ga.n_rows  = nr;
                q4g_tc_launch_hgemm_hip_bf16_t<q4::T_BF16>(s, ga, eff_cu);
            }
            return;
        }
        switch (a.w.type) {
            case q4::T_I8G128: q4g_tc_launch_hgemm_hip_bf16_t<q4::T_I8G128>(s, ga, eff_cu); break;
            case q4::T_Q8_0:   q4g_tc_launch_hgemm_hip_bf16_t<q4::T_Q8_0>(s, ga, eff_cu); break;
            case q4::T_Q4_K:   q4g_tc_launch_hgemm_hip_bf16_t<q4::T_Q4_K>(s, ga, eff_cu); break;
            case q4::T_Q5_K:   q4g_tc_launch_hgemm_hip_bf16_t<q4::T_Q5_K>(s, ga, eff_cu); break;
            case q4::T_Q6_K:   q4g_tc_launch_hgemm_hip_bf16_t<q4::T_Q6_K>(s, ga, eff_cu); break;
            default:           q4g_tc_launch_hgemm_hip_bf16_t<q4::T_BF16>(s, ga, eff_cu); break;
        }
        return;
    }
#endif
    if (!reuse_x) {
        q4a_tc_x xa{};
        xa.x      = a.x;
        xa.ldx    = a.ldx;
        xa.n_in   = a.w.n_in;
        xa.ldk    = ldk;
        xa.T      = a.T;
        xa.x16    = b.x16;
        xa.x16_lo = fp22 ? b.x16_lo : nullptr;
        xa.inv_cs = b.inv_cs;
        auto * kx = fp22 ? &q4k_tc_x_entry<Q4_TC_NT, true> : &q4k_tc_x_entry<Q4_TC_NT, false>;
        Q4_LAUNCH(kx, dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) Q4_TC_NT), 16 * sizeof(float), s, xa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!fp22 && q4g_tc_hip_f16_direct_ok(a) && q4g_gemm_tc_supported()) {
        q4a_tc_gemm ga{};
        ga.mm      = a;
        ga.w16     = nullptr;
        ga.w16_lo  = nullptr;
        ga.x16     = b.x16;
        ga.x16_lo  = nullptr;
        ga.inv_wr  = nullptr;
        ga.inv_cs  = b.inv_cs;
        ga.row_off = 0;
        ga.n_rows  = a.w.n_out;
        ga.ldk     = ldk;
        ga.is_f8   = 0;
        ga.swz     = swz;
        const int eff_cu = (scale_n_cu > 0) ? scale_n_cu : ((caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 0);
        switch (a.w.type) {
            case q4::T_Q6_K: q4g_tc_launch_hgemm_hip_f16_t<q4::T_Q6_K>(s, ga, eff_cu); return;
            case q4::T_Q8_0: q4g_tc_launch_hgemm_hip_f16_t<q4::T_Q8_0>(s, ga, eff_cu); return;
            case q4::T_Q4_K: q4g_tc_launch_hgemm_hip_f16_t<q4::T_Q4_K>(s, ga, eff_cu); return;
            case q4::T_Q5_K: q4g_tc_launch_hgemm_hip_f16_t<q4::T_Q5_K>(s, ga, eff_cu); return;
            case q4::T_F16:  q4g_tc_launch_hgemm_hip_f16_t<q4::T_F16>(s, ga, eff_cu);  return;
            case q4::T_F32:  q4g_tc_launch_hgemm_hip_f16_t<q4::T_F32>(s, ga, eff_cu);  return;
            default: break;
        }
    }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if ((kernels2 || a.w.type == q4::T_BF16) && !fp22 && q4g_tc_bf16_direct_ok(a.w) && q4g_tc_v70_bf16_capable()) {
        q4a_tc_gemm ga{};
        ga.mm      = a;
        ga.w16     = nullptr;
        ga.w16_lo  = nullptr;
        ga.x16     = b.x16;
        ga.x16_lo  = nullptr;
        ga.inv_wr  = nullptr;
        ga.inv_cs  = b.inv_cs;
        ga.row_off = 0;
        ga.n_rows  = a.w.n_out;
        ga.ldk     = ldk;
        ga.is_f8   = 0;
        ga.swz     = swz;
        const int eff_cu = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
        q4g_tc_launch_hgemm_v70_bf16(s, ga, eff_cu);
        return;
    }
#endif
    int64_t strip = (int64_t) (b.cap_w16 / (uint64_t) ldk);
    if (strip > (int64_t) b.cap_wr) {
        strip = (int64_t) b.cap_wr;
    }
    strip = (strip / 128) * 128;
    if (strip < 128) {
        strip = a.w.n_out;
    }
    for (int32_t r0 = 0; r0 < a.w.n_out; r0 += (int32_t) strip) {
        const int32_t nr = (a.w.n_out - r0 < strip) ? (a.w.n_out - r0) : (int32_t) strip;
        q4a_tc_w      wa{};
        wa.w       = a.w;
        wa.row_off = r0;
        wa.n_rows  = nr;
        wa.ldk     = ldk;
        const bool w_split =
            fp22 && !q4g_tc_w_exact_f16(a.w.type) && !(kernels2 && (a.w.type == q4::T_BF16 || a.w.type == q4::T_I8G128));
        wa.w16             = b.w16;
        wa.w16_lo          = w_split ? b.w16_lo : nullptr;
        wa.inv_wr          = b.inv_wr;
        if (w_split) {
            q4g_tc_dequant_w<true>(s, wa);
        } else {
            q4g_tc_dequant_w<false>(s, wa);
        }

        q4a_tc_gemm ga{};
        ga.mm      = a;
        ga.w16     = b.w16;
        ga.w16_lo  = w_split ? b.w16_lo : nullptr;
        ga.x16     = b.x16;
        ga.x16_lo  = fp22 ? b.x16_lo : nullptr;
        ga.inv_wr  = b.inv_wr;
        ga.inv_cs  = b.inv_cs;
        ga.row_off = r0;
        ga.n_rows  = nr;
        ga.ldk     = ldk;
        ga.is_f8   = (a.w.type == q4::T_F8_E4M3) ? 1 : 0;
        ga.swz     = swz;
        if (!fp22) {
            const int h_cu =
                scale_n_cu > 0 ? scale_n_cu : ((kernels2 && caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 0);
            q4g_tc_launch_hgemm(s, ga, h_cu);
        } else if (w_split) {
            q4g_tc_launch_hgemm_fp22(s, ga, scale_n_cu);
        } else {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            const int x22_cu =
                scale_n_cu > 0 ? scale_n_cu : ((kernels2 && caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 0);
            q4g_tc_launch_hgemm_x22(s, ga, x22_cu);
#else
            q4g_tc_launch_hgemm_x22(s, ga, scale_n_cu);
#endif
        }
    }
}

bool q4g_hc_down_v70_bf16_supported(const q4a_mm & a0, const q4a_mm & a1) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return a0.cols == nullptr && a0.tiles == nullptr && a1.cols == nullptr && a1.tiles == nullptr &&
           a0.T > 0 && a1.T == a0.T && a0.x != nullptr && a1.x == a0.x && a1.ldx == a0.ldx &&
           a0.w.n_in == a1.w.n_in && a0.w.type == a1.w.type &&
           a0.w.n_out > 0 && a1.w.n_out > 0 && a1.w.n_out <= 16 &&
           q4g_tc_bf16_direct_ok(a0.w) && q4g_tc_bf16_direct_ok(a1.w) && q4g_tc_v70_bf16_capable();
#else
    (void) a0;
    (void) a1;
    return false;
#endif
}

void q4g_hc_down_v70_bf16(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, const q4g_tc_bufs & b,
                          const q4_gpu_caps * caps) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static const bool hcd_dir_on = []() {
        const char * e = std::getenv("MAYA_Q4_V70_HCD_DIR");
        return e == nullptr || e[0] == '\0' || e[0] != '0';
    }();
    const bool direct_x = hcd_dir_on && caps != nullptr && caps->cc == 70 &&
                          ((uintptr_t) a0.x & 15u) == 0u && (a0.ldx & 7) == 0 && (a0.w.n_in & 31) == 0;
    const int32_t ldk = direct_x ? a0.ldx : q4k_tc_ldk(a0.w.n_in);
    if (!direct_x) {
        q4a_tc_x xa{};
        xa.x      = a0.x;
        xa.ldx    = a0.ldx;
        xa.n_in   = a0.w.n_in;
        xa.ldk    = ldk;
        xa.T      = a0.T;
        xa.x16    = b.x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = b.inv_cs;
        auto * kx = &q4k_tc_x_entry<Q4_TC_NT, false>;
        Q4_LAUNCH(kx, dim3((unsigned) a0.T, 1u, 1u), dim3((unsigned) Q4_TC_NT), 16 * sizeof(float), s, xa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    const uint16_t * const x16_p = direct_x ? nullptr : b.x16;
    const float * const    ics_p = direct_x ? nullptr : b.inv_cs;
    const int  eff_cu = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
    const int  ctas64 = ((a0.w.n_out + 127) / 128) * ((a0.T + 63) / 64);
    const bool use32  = (a0.T <= 32) || (ctas64 < eff_cu);
    if (use32) {
        const dim3   gr((unsigned) ((a0.w.n_out + 127) / 128), (unsigned) ((a0.T + 31) / 32), 1u);
        const size_t sm = q4k_tc_v70_hc_down_bf16_lds<32>();
        auto *       kd = (a0.w.type == q4::T_I8G128) ? &q4k_tc_hc_down_v70_bf16_entry<true, 32>
                                                      : &q4k_tc_hc_down_v70_bf16_entry<false, 32>;
        Q4_LAUNCH(kd, gr, dim3((unsigned) Q4_TC_NT), sm, s, a0, a1, x16_p, ics_p, ldk);
    } else {
        const dim3   gr((unsigned) ((a0.w.n_out + 127) / 128), (unsigned) ((a0.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_v70_hc_down_bf16_lds<64>();
        auto *       kd = (a0.w.type == q4::T_I8G128) ? &q4k_tc_hc_down_v70_bf16_entry<true, 64>
                                                      : &q4k_tc_hc_down_v70_bf16_entry<false, 64>;
        Q4_LAUNCH(kd, gr, dim3((unsigned) Q4_TC_NT), sm, s, a0, a1, x16_p, ics_p, ldk);
    }
    Q4G_CHECK(Q4G(GetLastError)());
#else
    (void) s;
    (void) a0;
    (void) a1;
    (void) b;
    (void) caps;
#endif
}

bool q4g_hc_down_hip_bf16_supported(const q4a_mm & a0, const q4a_mm & a1, const q4_gpu_caps * caps) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    const size_t sm_lim = (caps != nullptr && caps->smem_per_block > 0) ? caps->smem_per_block : 65536u;
    return a0.cols == nullptr && a0.tiles == nullptr && a1.cols == nullptr && a1.tiles == nullptr &&
           a0.T > 0 && a1.T == a0.T && a0.x != nullptr && a1.x == a0.x && a1.ldx == a0.ldx &&
           (a0.ldx & 3) == 0 && ((uintptr_t) a0.x & 15u) == 0u && a0.w.n_in == a1.w.n_in &&
           a0.w.type == a1.w.type && a0.w.n_out > 0 && a1.w.n_out > 0 && a1.w.n_out <= 16 &&
           q4g_tc_hip_bf16_direct_ok(a0.w) && q4g_tc_hip_bf16_direct_ok(a1.w) &&
           sm_lim >= q4k_tc_hc_down_hip_bf16_lds() && q4g_gemm_tc_supported();
#else
    (void) a0;
    (void) a1;
    (void) caps;
    return false;
#endif
}

void q4g_hc_down_hip_bf16(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, const q4g_tc_bufs & b,
                          bool reuse_x) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    const int32_t ldk = q4k_tc_ldk(a0.w.n_in);
    if (!reuse_x) {
        q4a_tc_x xa{};
        xa.x      = a0.x;
        xa.ldx    = a0.ldx;
        xa.n_in   = a0.w.n_in;
        xa.ldk    = ldk;
        xa.T      = a0.T;
        xa.x16    = b.x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = nullptr;
        Q4_LAUNCH((&q4k_tc_x_bf16_entry), dim3((unsigned) a0.T, 1u, 1u), dim3((unsigned) Q4_TC_NT), 0u, s, xa);
        Q4G_CHECK(Q4G(GetLastError)());
    }
    const dim3   gr((unsigned) ((a0.w.n_out + 127) / 128), (unsigned) ((a0.T + 127) / 128), 1u);
    const size_t sm = q4k_tc_hc_down_hip_bf16_lds();
    void (*k)(const q4a_mm, const q4a_mm, const uint16_t *, int32_t) = &q4k_tc_hc_down_hip_bf16_entry<q4::T_BF16>;
    switch (a0.w.type) {
        case q4::T_I8G128: k = &q4k_tc_hc_down_hip_bf16_entry<q4::T_I8G128>; break;
        case q4::T_Q8_0:   k = &q4k_tc_hc_down_hip_bf16_entry<q4::T_Q8_0>; break;
        case q4::T_Q4_K:   k = &q4k_tc_hc_down_hip_bf16_entry<q4::T_Q4_K>; break;
        case q4::T_Q5_K:   k = &q4k_tc_hc_down_hip_bf16_entry<q4::T_Q5_K>; break;
        case q4::T_Q6_K:   k = &q4k_tc_hc_down_hip_bf16_entry<q4::T_Q6_K>; break;
        default: break;
    }
    Q4_LAUNCH(k, gr, dim3((unsigned) Q4_TC_NT), sm, s, a0, a1, b.x16, ldk);
    Q4G_CHECK(Q4G(GetLastError)());
#else
    (void) s;
    (void) a0;
    (void) a1;
    (void) b;
    (void) reuse_x;
#endif
}

bool q4g_hc_down_tc_supported(const q4a_mm & a) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static q4g_cuda_cap_cache c;
    constexpr size_t sm = 2 * (128 + 32 + 8) * 64 * sizeof(uint16_t) + 32 * sizeof(float);
    return a.epi == q4_epi_scale_silu_lo && a.w.type == q4::T_Q8_0 && a.w.n_in == 8192 && a.w.n_out == 260 &&
           a.ldx % 4 == 0 && (reinterpret_cast<uintptr_t>(a.x) & 15u) == 0 &&
           c.query(&q4k_tc_hc_down_entry, 80, sm, q4g_peer_context_generation());
#else
    (void) a;
    return false;
#endif
}

void q4g_hc_down_tc(q4g_stream_t s, const q4a_mm & a, const q4g_tc_bufs & b) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4a_tc_w wa{};
    wa.w      = a.w;
    wa.ldk    = a.w.n_in;
    wa.n_rows = a.w.n_out;
    wa.w16    = b.w16;
    wa.inv_wr = b.inv_wr;
    q4g_tc_dequant_w<false>(s, wa);

    q4a_tc_gemm g{};
    g.mm      = a;
    g.w16     = b.w16;
    g.inv_wr  = b.inv_wr;
    g.n_rows  = wa.n_rows;
    g.ldk     = wa.ldk;
    constexpr size_t sm = 2 * (128 + 32 + 8) * 64 * sizeof(uint16_t) + 32 * sizeof(float);
    Q4_LAUNCH((&q4k_tc_hc_down_entry), dim3(2, (unsigned) (a.T + 31) / 32), dim3(512), sm, s, g);
    Q4G_CHECK(Q4G(GetLastError)());
#else
    (void) s;
    (void) a;
    (void) b;
#endif
}

bool q4g_hc_mix4_supported(const q4a_hc_mix & a) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static q4g_cuda_cap_cache c_wmma;
    return a.hc == 4 && a.n_embd % 32 == 0 &&
           (q4g_tc_ampere_supported() ||
            c_wmma.query(&q4k_tc_mix4_wmma_entry, 70, 32768u, q4g_peer_context_generation()));
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    return a.hc == 4 && a.n_embd % 32 == 0 && q4g_gemm_tc_supported();
#else
    (void) a;
    return false;
#endif
}

void q4g_hc_up_mix_tc(q4g_stream_t s, const q4a_hc_mix & a, const q4g_tc_bufs & b, int32_t t_strip, bool mix4,
                      const q4_gpu_caps * caps, bool kernels2) {
    if (a.T <= 0 || a.n_embd <= 0 || a.hc <= 0) {
        return;
    }
    const int     scale_n_cu = caps != nullptr ? caps->tc_tile_n_cu() : 0;
    const int32_t swz        = q4g_tc_swizzle_for_caps(caps, kernels2);
    const int32_t D   = a.hc * a.n_embd;
    const int32_t ldk = q4k_tc_ldk(a.w_up.n_in);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (kernels2 && mix4 && q4g_tc_hip_bf16_direct_ok(a.w_up) && q4g_gemm_tc_supported()) {
        q4a_tc_x xa{};
        xa.x      = a.lo;
        xa.ldx    = a.ldl;
        xa.n_in   = a.w_up.n_in;
        xa.ldk    = ldk;
        xa.T      = a.T;
        xa.x16    = b.x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = nullptr;
        Q4_LAUNCH((&q4k_tc_x_bf16_entry), dim3((unsigned) a.T, 1u, 1u), dim3((unsigned) Q4_TC_NT), 0u, s, xa);
        Q4G_CHECK(Q4G(GetLastError)());

        q4a_mm gm{};
        gm.w     = a.w_up;
        gm.x     = a.lo;
        gm.ldx   = a.ldl;
        gm.y     = a.mixed;
        gm.ldy   = a.ldm;
        gm.T     = a.T;
        gm.epi   = q4_epi_scale;
        gm.alpha = a.w_up.scale;

        q4a_tc_gemm ga{};
        ga.mm      = gm;
        ga.x16     = b.x16;
        ga.row_off = 0;
        ga.n_rows  = D;
        ga.ldk     = ldk;
        ga.swz     = swz;
        const dim3       grid((unsigned) a.n_embd / 32, (unsigned) (a.T + 63) / 64);
        constexpr size_t sm = q4k_tc_hgemm_amd_lds<128, 64>();
        void (*k)(const q4a_tc_gemm, const float *, int) = &q4k_tc_mix4_hip_bf16_entry<q4::T_BF16>;
        switch (a.w_up.type) {
            case q4::T_I8G128: k = &q4k_tc_mix4_hip_bf16_entry<q4::T_I8G128>; break;
            case q4::T_Q8_0:   k = &q4k_tc_mix4_hip_bf16_entry<q4::T_Q8_0>; break;
            case q4::T_Q4_K:   k = &q4k_tc_mix4_hip_bf16_entry<q4::T_Q4_K>; break;
            case q4::T_Q5_K:   k = &q4k_tc_mix4_hip_bf16_entry<q4::T_Q5_K>; break;
            case q4::T_Q6_K:   k = &q4k_tc_mix4_hip_bf16_entry<q4::T_Q6_K>; break;
            default: break;
        }
        Q4_LAUNCH(k, grid, dim3(Q4_TC_NT), sm, s, ga, a.xn, a.ldx);
        Q4G_CHECK(Q4G(GetLastError)());
        return;
    }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const bool use_v70_bf16 = kernels2 && mix4 && q4g_tc_bf16_direct_ok(a.w_up) && q4g_tc_v70_bf16_capable();
#else
    const bool use_v70_bf16 = false;
#endif
    if (!use_v70_bf16) {
        q4a_tc_w wa{};
        wa.w       = a.w_up;
        wa.row_off = 0;
        wa.n_rows  = D;
        wa.ldk     = ldk;
        wa.w16     = b.w16;
        wa.w16_lo  = nullptr;
        wa.inv_wr  = b.inv_wr;
        q4g_tc_dequant_w<false>(s, wa);
    }

    (void) mix4;  // used only by the CUDA build
    for (int32_t t0 = 0; t0 < a.T; t0 += t_strip) {
        const int32_t ts = (a.T - t0 < t_strip) ? (a.T - t0) : t_strip;
        q4a_tc_x      xa{};
        xa.x      = a.lo + (int64_t) t0 * a.ldl;
        xa.ldx    = a.ldl;
        xa.n_in   = a.w_up.n_in;
        xa.ldk    = ldk;
        xa.T      = ts;
        xa.x16    = b.x16;
        xa.x16_lo = nullptr;
        xa.inv_cs = b.inv_cs;
        auto * kx = &q4k_tc_x_entry<Q4_TC_NT, false>;
        Q4_LAUNCH(kx, dim3((unsigned) ts, 1u, 1u), dim3((unsigned) Q4_TC_NT), 16 * sizeof(float), s, xa);
        Q4G_CHECK(Q4G(GetLastError)());

        q4a_mm gm{};
        gm.w     = a.w_up;
        gm.x     = xa.x;
        gm.ldx   = a.ldl;
        gm.y     = b.hc_gate;
        gm.ldy   = D;
        gm.T     = ts;
        gm.epi   = q4_epi_scale;
        gm.alpha = a.w_up.scale;

        q4a_tc_gemm ga{};
        ga.mm      = gm;
        ga.w16     = use_v70_bf16 ? nullptr : b.w16;
        ga.w16_lo  = nullptr;
        ga.x16     = b.x16;
        ga.x16_lo  = nullptr;
        ga.inv_wr  = use_v70_bf16 ? nullptr : b.inv_wr;
        ga.inv_cs  = b.inv_cs;
        ga.row_off = 0;
        ga.n_rows  = D;
        ga.ldk     = ldk;
        ga.is_f8   = 0;
        ga.swz     = swz;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (mix4) {
            const float * xn = a.xn + (int64_t) t0 * a.ldx;
            ga.mm.y    = a.mixed + (int64_t) t0 * a.ldm;
            ga.mm.ldy  = a.ldm;
            const dim3 grid((unsigned) a.n_embd / 32, (unsigned) (ts + 63) / 64);
            if (use_v70_bf16) {
                const dim3   grid128((unsigned) a.n_embd / 32, (unsigned) (ts + 127) / 128);
                const size_t sm = q4k_tc_v70_mix4_bf16_lds();
                auto *       km = (a.w_up.type == q4::T_I8G128) ? &q4k_tc_mix4_v70_bf16_entry<true>
                                                                : &q4k_tc_mix4_v70_bf16_entry<false>;
                Q4_LAUNCH(km, grid128, dim3(Q4_TC_NT), sm, s, ga, xn, a.ldx);
            } else if (q4g_tc_ampere_supported()) {
                constexpr size_t sm = 2 * (128 + 64) * Q4_TC_BK * sizeof(uint16_t);
                auto *           k  = &q4k_tc_mix4_entry;
                Q4_LAUNCH(k, grid, dim3(Q4_TC_NT), sm, s, ga, xn, a.ldx);
            } else {
                constexpr size_t sm = 32768u;
                auto *           k  = &q4k_tc_mix4_wmma_entry;
                Q4_LAUNCH(k, grid, dim3(Q4_TC_NT), sm, s, ga, xn, a.ldx);
            }
            Q4G_CHECK(Q4G(GetLastError)());
            continue;
        }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (mix4) {
            const float * xn = a.xn + (int64_t) t0 * a.ldx;
            ga.mm.y    = a.mixed + (int64_t) t0 * a.ldm;
            ga.mm.ldy  = a.ldm;
            const dim3 grid((unsigned) a.n_embd / 32, (unsigned) (ts + 63) / 64);
            constexpr size_t sm = q4k_tc_hgemm_amd_lds<128, 64>();
            auto * k = &q4k_tc_mix4_amd_entry;
            Q4_LAUNCH(k, grid, dim3(Q4_TC_NT), sm, s, ga, xn, a.ldx);
            Q4G_CHECK(Q4G(GetLastError)());
            continue;
        }
#endif
        q4g_tc_launch_hgemm(s, ga, scale_n_cu);

        q4a_tc_hcmix hm{};
        hm.gate   = b.hc_gate;
        hm.xn     = a.xn;
        hm.mixed  = a.mixed;
        hm.ldx    = a.ldx;
        hm.ldm    = a.ldm;
        hm.t0     = t0;
        hm.ts     = ts;
        hm.hc     = a.hc;
        hm.n_embd = a.n_embd;
        const unsigned gx = (unsigned) (((int64_t) ts * a.n_embd + Q4_TC_NT - 1) / Q4_TC_NT);
        auto *         kh = &q4k_tc_hcmix_entry<Q4_TC_NT>;
        Q4_LAUNCH(kh, dim3(gx, 1u, 1u), dim3((unsigned) Q4_TC_NT), 0, s, hm);
        Q4G_CHECK(Q4G(GetLastError)());
    }
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_hc_up_mix_hip_bf16_direct(q4g_stream_t s, const q4a_hc_mix & a, const uint16_t * xn16, int32_t ldx16,
                                   uint16_t * w16_scratch, uint64_t cap_w16) {
    if (a.T <= 0 || a.n_embd <= 0 || a.hc <= 0) {
        return;
    }
    const int32_t D   = a.hc * a.n_embd;
    const int32_t ldk = q4k_tc_ldk(a.w_up.n_in);
    q4a_mm        gm{};
    gm.w     = a.w_up;
    gm.x     = a.lo;
    gm.ldx   = a.ldl;
    gm.y     = a.mixed;
    gm.ldy   = a.ldm;
    gm.T     = a.T;
    gm.epi   = q4_epi_scale;
    gm.alpha = a.w_up.scale;

    q4a_tc_gemm ga{};
    ga.mm      = gm;
    ga.w16     = nullptr;
    ga.x16     = nullptr;
    ga.row_off = 0;
    ga.n_rows  = D;
    ga.ldk     = ldk;
    ga.swz     = 0;
    const bool is_quant = (a.w_up.type == q4::T_Q8_0 || a.w_up.type == q4::T_Q4_K || a.w_up.type == q4::T_Q5_K ||
                           a.w_up.type == q4::T_Q6_K);
    uint32_t wtype_run  = a.w_up.type;
    if (is_quant && a.T > 512 && w16_scratch != nullptr && cap_w16 >= (uint64_t) D * (uint64_t) ldk) {
        q4a_tc_w wa{};
        wa.w       = a.w_up;
        wa.row_off = 0;
        wa.n_rows  = D;
        wa.ldk     = ldk;
        wa.w16     = w16_scratch;
        q4g_tc_dequant_w_bf16(s, wa);
        ga.w16    = w16_scratch;
        wtype_run = q4::T_BF16;
    }
    const dim3       grid((unsigned) a.n_embd / 32, (unsigned) (a.T + 63) / 64);
    constexpr size_t sm = q4k_tc_hgemm_amd_lds<128, 64>();
    if (xn16 != nullptr) {
        void (*k)(const q4a_tc_gemm, const void *, int) = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_BF16, true>;
        switch (wtype_run) {
            case q4::T_I8G128: k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_I8G128, true>; break;
            case q4::T_Q8_0:   k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_Q8_0, true>; break;
            case q4::T_Q4_K:   k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_Q4_K, true>; break;
            case q4::T_Q5_K:   k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_Q5_K, true>; break;
            case q4::T_Q6_K:   k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_Q6_K, true>; break;
            default: break;
        }
        Q4_LAUNCH(k, grid, dim3(Q4_TC_NT), sm, s, ga, (const void *) xn16, ldx16);
    } else {
        void (*k)(const q4a_tc_gemm, const void *, int) = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_BF16, false>;
        switch (wtype_run) {
            case q4::T_I8G128: k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_I8G128, false>; break;
            case q4::T_Q8_0:   k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_Q8_0, false>; break;
            case q4::T_Q4_K:   k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_Q4_K, false>; break;
            case q4::T_Q5_K:   k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_Q5_K, false>; break;
            case q4::T_Q6_K:   k = &q4k_tc_mix4_hip_bf16_direct_entry<q4::T_Q6_K, false>; break;
            default: break;
        }
        Q4_LAUNCH(k, grid, dim3(Q4_TC_NT), sm, s, ga, (const void *) a.xn, a.ldx);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}

void q4g_gemm_tc_hip_i8g128(q4g_stream_t s, const q4a_mm & a, const uint8_t * xq, const q4_gpu_caps * caps) {
    if (a.T <= 0 || a.w.n_out <= 0) {
        return;
    }
    const int      eff_cu = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 0;
    const uint64_t xq_rb  = q4_i8g128_row_bytes(a.w.n_in);
    q4a_tc_gemm    ga{};
    ga.mm      = a;
    ga.row_off = 0;
    ga.n_rows  = a.w.n_out;
    ga.ldk     = a.w.n_in;
    ga.swz     = q4g_tc_swizzle_for_caps(caps, true);

    q4g_tc_tile tile{64, 64};
    if (eff_cu > 0 && eff_cu <= 48) {
        // On 40-CU gfx1151, 128x64 / 64x128 halves VGPRs (~128 vs 200 -> 2x occupancy) and overlaps g+1 prefetch.
        if (ga.n_rows >= 128 && ga.mm.T >= 64) {
            tile = {128, 64};
        } else if (ga.mm.T >= 128) {
            tile = {64, 128};
        }
    } else if (eff_cu > 0) {
        tile = q4g_tc_pick_tile(ga.n_rows, ga.mm.T, eff_cu, true);
    } else if (ga.n_rows >= 128 && ga.mm.T >= 128) {
        tile = {128, 128};
    } else if (ga.n_rows >= 128) {
        tile = {128, 64};
    } else if (ga.mm.T >= 128) {
        tile = {64, 128};
    }
    if (tile.bm == 128 && tile.bn == 128) {
        auto *       k  = &q4k_tc_hgemm_hip_i8g128_entry<128, 128>;
        const dim3   gr((unsigned) ((ga.n_rows + 127) / 128), (unsigned) ((ga.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_hip_i8g128_lds<128, 128>();
        Q4_LAUNCH(k, gr, dim3(Q4_TC_NT), sm, s, ga, xq, xq_rb);
    } else if (tile.bm == 128 && tile.bn == 64) {
        auto *       k  = &q4k_tc_hgemm_hip_i8g128_entry<128, 64>;
        const dim3   gr((unsigned) ((ga.n_rows + 127) / 128), (unsigned) ((ga.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_hip_i8g128_lds<128, 64>();
        Q4_LAUNCH(k, gr, dim3(Q4_TC_NT), sm, s, ga, xq, xq_rb);
    } else if (tile.bm == 64 && tile.bn == 128) {
        auto *       k  = &q4k_tc_hgemm_hip_i8g128_entry<64, 128>;
        const dim3   gr((unsigned) ((ga.n_rows + 63) / 64), (unsigned) ((ga.mm.T + 127) / 128), 1u);
        const size_t sm = q4k_tc_hgemm_hip_i8g128_lds<64, 128>();
        Q4_LAUNCH(k, gr, dim3(Q4_TC_NT), sm, s, ga, xq, xq_rb);
    } else {
        auto *       k  = &q4k_tc_hgemm_hip_i8g128_entry<64, 64>;
        const dim3   gr((unsigned) ((ga.n_rows + 63) / 64), (unsigned) ((ga.mm.T + 63) / 64), 1u);
        const size_t sm = q4k_tc_hgemm_hip_i8g128_lds<64, 64>();
        Q4_LAUNCH(k, gr, dim3(Q4_TC_NT), sm, s, ga, xq, xq_rb);
    }
    Q4G_CHECK(Q4G(GetLastError)());
}
#endif

void q4g_gemm_tc_check() {
    q4g_check_kernel(&q4k_tc_x_entry<Q4_TC_NT, true>, Q4_TC_NT, "q4k_tc_x_to_f16<256, true>");
    q4g_check_kernel(&q4k_tc_hcmix_entry<Q4_TC_NT>, Q4_TC_NT, "q4k_tc_hc_mix_gate<256>");
    q4g_check_kernel(&q4k_tc_w_entry<Q4_TC_NT, q4::T_I8G128, false>, Q4_TC_NT, "q4k_tc_w<I8G128, false>");
    q4g_check_kernel(&q4k_tc_w_entry<Q4_TC_NT, q4::T_I8G128, true>, Q4_TC_NT, "q4k_tc_w<I8G128, true>");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4k_tc_hgemm_entry<64, 64>, Q4_TC_NT, "q4k_tc_hgemm<64,64>");
    if (q4g_tc_ampere_supported()) {
        q4g_check_kernel(&q4k_tc_ampere_fp22_entry, 512, "q4k_tc_ampere_fp22");
        q4g_check_kernel(&q4k_tc_hc_down_entry, 512, "q4k_tc_hc_down");
    }
    q4g_check_kernel(&q4k_tc_mix4_entry, Q4_TC_NT, "q4k_tc_mix4");
    constexpr size_t sm_db = 2u * 4u * 128u * (size_t) Q4_TC_STR * sizeof(uint16_t);
    if (q4g_tc_fp22_db_ready()) {
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_hgemm_fp22_db_entry,
                                     Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) sm_db);
        (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_hgemm_fp22_db_entry,
                                     Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    }
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_mix4_wmma_entry,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    q4g_check_kernel(&q4k_tc_hgemm_fp22_db_entry, Q4_TC_NT, "q4k_tc_hgemm_fp22_db");
    q4g_check_kernel(&q4k_tc_mix4_wmma_entry, Q4_TC_NT, "q4k_tc_mix4_wmma");
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_hgemm_fp22_entry<128, 64>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_hgemm_fp22_entry<128, 128>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_hgemm_x22_entry<128, 128>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    q4g_check_kernel(&q4k_tc_hgemm_fp22_entry<128, 128>, Q4_TC_NT, "q4k_tc_hgemm_fp22<128,128>");
    q4g_check_kernel(&q4k_tc_hgemm_fp22_entry<128, 64>, Q4_TC_NT, "q4k_tc_hgemm_fp22<128,64>");
    q4g_check_kernel(&q4k_tc_hgemm_fp22_entry<64, 128>, Q4_TC_NT, "q4k_tc_hgemm_fp22<64,128>");
    q4g_check_kernel(&q4k_tc_hgemm_fp22_entry<64, 64>, Q4_TC_NT, "q4k_tc_hgemm_fp22<64,64>");
    q4g_check_kernel(&q4k_tc_hgemm_x22_entry<128, 128>, Q4_TC_NT, "q4k_tc_hgemm_x22<128,128>");
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_hgemm_entry<128, 128>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_hgemm_entry<128, 64>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_hgemm_entry<64, 128>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    (void) Q4G(FuncSetAttribute)((const void *) &q4k_tc_hgemm_entry<64, 64>,
                                 Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
    q4g_check_kernel(&q4k_tc_hgemm_x22_entry<128, 64>, Q4_TC_NT, "q4k_tc_hgemm_x22<128,64>");
    q4g_check_kernel(&q4k_tc_hgemm_x22_entry<64, 128>, Q4_TC_NT, "q4k_tc_hgemm_x22<64,128>");
    q4g_check_kernel(&q4k_tc_hgemm_x22_entry<64, 64>, Q4_TC_NT, "q4k_tc_hgemm_x22<64,64>");
    q4g_check_kernel(&q4k_tc_hgemm_x22_entry<64, 32>, Q4_TC_NT, "q4k_tc_hgemm_x22<64,32>");
    q4g_check_kernel(&q4k_tc_hgemm_entry<128, 128>, Q4_TC_NT, "q4k_tc_hgemm<128,128>");
    q4g_check_kernel(&q4k_tc_hgemm_entry<128, 64>, Q4_TC_NT, "q4k_tc_hgemm<128,64>");
    q4g_check_kernel(&q4k_tc_hgemm_entry<64, 128>, Q4_TC_NT, "q4k_tc_hgemm<64,128>");
    if (q4g_tc_v70_bf16_capable()) {
        auto prep = [](const void * fn, const char * nm, int nt = Q4_TC_NT) {
            (void) Q4G(FuncSetAttribute)(fn, Q4G(FuncAttributePreferredSharedMemoryCarveout), 100);
            q4g_check_kernel(fn, nt, nm);
        };
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<128, 128, false>, "q4k_tc_hgemm_v70_bf16<128,128>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<128, 64, false>, "q4k_tc_hgemm_v70_bf16<128,64>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 128, false>, "q4k_tc_hgemm_v70_bf16<64,128>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 64, false>, "q4k_tc_hgemm_v70_bf16<64,64>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 32, false>, "q4k_tc_hgemm_v70_bf16<64,32>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<32, 16, false, 64>, "q4k_tc_hgemm_v70_bf16<32,16>", 64);
        prep((const void *) &q4k_tc_mix4_v70_bf16_entry<false>, "q4k_tc_mix4_v70_bf16");
        prep((const void *) &q4k_tc_hc_down_v70_bf16_entry<false, 64>, "q4k_tc_hc_down_v70_bf16<64>");
        prep((const void *) &q4k_tc_hc_down_v70_bf16_entry<false, 32>, "q4k_tc_hc_down_v70_bf16<32>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<128, 128, true>, "q4k_tc_hgemm_v70_i8<128,128>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<128, 64, true>, "q4k_tc_hgemm_v70_i8<128,64>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 128, true>, "q4k_tc_hgemm_v70_i8<64,128>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 64, true>, "q4k_tc_hgemm_v70_i8<64,64>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<64, 32, true>, "q4k_tc_hgemm_v70_i8<64,32>");
        prep((const void *) &q4k_tc_hgemm_v70_bf16_entry<32, 16, true, 64>, "q4k_tc_hgemm_v70_i8<32,16>", 64);
        prep((const void *) &q4k_tc_mix4_v70_bf16_entry<true>, "q4k_tc_mix4_v70_i8");
        prep((const void *) &q4k_tc_hc_down_v70_bf16_entry<true, 64>, "q4k_tc_hc_down_v70_i8<64>");
        prep((const void *) &q4k_tc_hc_down_v70_bf16_entry<true, 32>, "q4k_tc_hc_down_v70_i8<32>");
    }
#elif defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (q4g_gemm_tc_supported()) {
        q4g_check_kernel(&q4k_tc_hgemm_fp22_entry<128, 128>, Q4_TC_NT, "q4k_tc_hgemm_fp22<128,128>");
        q4g_check_kernel(&q4k_tc_hgemm_fp22_entry<128, 64>, Q4_TC_NT, "q4k_tc_hgemm_fp22<128,64>");
        q4g_check_kernel(&q4k_tc_hgemm_x22_entry<128, 128>, Q4_TC_NT, "q4k_tc_hgemm_x22<128,128>");
        q4g_check_kernel(&q4k_tc_hgemm_entry<128, 128>, Q4_TC_NT, "q4k_tc_hgemm<128,128>");
        q4g_check_kernel(&q4k_tc_hgemm_entry<128, 64>, Q4_TC_NT, "q4k_tc_hgemm<128,64>");
        q4g_check_kernel(&q4k_tc_hgemm_entry<64, 64>, Q4_TC_NT, "q4k_tc_hgemm<64,64>");
        q4g_check_kernel(&q4k_tc_mix4_amd_entry, Q4_TC_NT, "q4k_tc_mix4_amd");
        q4g_check_kernel(&q4k_tc_x_bf16_entry, Q4_TC_NT, "q4k_tc_x_bf16");
        q4g_check_kernel(&q4k_tc_hgemm_hip_bf16_entry<128, 128, q4::T_BF16>, Q4_TC_NT,
                         "q4k_tc_hgemm_hip_bf16<128,128,BF16>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_bf16_entry<128, 64, q4::T_BF16>, Q4_TC_NT,
                         "q4k_tc_hgemm_hip_bf16<128,64,BF16>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_bf16_entry<64, 128, q4::T_BF16>, Q4_TC_NT,
                         "q4k_tc_hgemm_hip_bf16<64,128,BF16>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_bf16_entry<64, 64, q4::T_BF16>, Q4_TC_NT,
                         "q4k_tc_hgemm_hip_bf16<64,64,BF16>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_bf16_entry<128, 128, q4::T_I8G128>, Q4_TC_NT,
                         "q4k_tc_hgemm_hip_bf16<128,128,I8G128>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_bf16_entry<64, 128, q4::T_I8G128>, Q4_TC_NT,
                         "q4k_tc_hgemm_hip_bf16<64,128,I8G128>");
        q4g_check_kernel(&q4k_tc_mix4_hip_bf16_entry<q4::T_BF16>, Q4_TC_NT, "q4k_tc_mix4_hip_bf16<BF16>");
        q4g_check_kernel(&q4k_tc_mix4_hip_bf16_entry<q4::T_I8G128>, Q4_TC_NT, "q4k_tc_mix4_hip_bf16<I8G128>");
        q4g_check_kernel(&q4k_tc_mix4_hip_bf16_direct_entry<q4::T_BF16, false>, Q4_TC_NT,
                         "q4k_tc_mix4_hip_bf16_direct<BF16,false>");
        q4g_check_kernel(&q4k_tc_mix4_hip_bf16_direct_entry<q4::T_BF16, true>, Q4_TC_NT,
                         "q4k_tc_mix4_hip_bf16_direct<BF16,true>");
        q4g_check_kernel(&q4k_tc_mix4_hip_bf16_direct_entry<q4::T_I8G128, false>, Q4_TC_NT,
                         "q4k_tc_mix4_hip_bf16_direct<I8G128,false>");
        q4g_check_kernel(&q4k_tc_mix4_hip_bf16_direct_entry<q4::T_I8G128, true>, Q4_TC_NT,
                         "q4k_tc_mix4_hip_bf16_direct<I8G128,true>");
        q4g_check_kernel(&q4k_tc_hc_down_hip_bf16_entry<q4::T_BF16>, Q4_TC_NT, "q4k_tc_hc_down_hip_bf16<BF16>");
        q4g_check_kernel(&q4k_tc_hc_down_hip_bf16_entry<q4::T_I8G128>, Q4_TC_NT, "q4k_tc_hc_down_hip_bf16<I8G128>");
        q4g_check_kernel(&q4k_tc_w_bf16_entry<q4::T_Q8_0>, Q4_TC_NT, "q4k_tc_w_bf16<Q8_0>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_bf16_entry<128, 128, q4::T_Q8_0>, Q4_TC_NT,
                         "q4k_tc_hgemm_hip_bf16<128,128,Q8_0>");
        q4g_check_kernel(&q4k_tc_mix4_hip_bf16_direct_entry<q4::T_Q8_0, true>, Q4_TC_NT,
                         "q4k_tc_mix4_hip_bf16_direct<Q8_0,true>");
        q4g_check_kernel(&q4k_tc_hc_down_hip_bf16_entry<q4::T_Q8_0>, Q4_TC_NT, "q4k_tc_hc_down_hip_bf16<Q8_0>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_i8g128_entry<128, 128>, Q4_TC_NT, "q4k_tc_hgemm_hip_i8g128<128,128>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_i8g128_entry<128, 64>, Q4_TC_NT, "q4k_tc_hgemm_hip_i8g128<128,64>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_i8g128_entry<64, 128>, Q4_TC_NT, "q4k_tc_hgemm_hip_i8g128<64,128>");
        q4g_check_kernel(&q4k_tc_hgemm_hip_i8g128_entry<64, 64>, Q4_TC_NT, "q4k_tc_hgemm_hip_i8g128<64,64>");
    }
#endif
}
