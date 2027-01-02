// Spec: docs/maya-core/spec/backend-table.md
// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
//
// q4g_rdna_h41i.cu - Clean-room CUDA / HIP / Q4_GPU_EMU entry points and host
// launchers for H41i (AMD RDNA 3 / 3.5 / 4 HIP speed pack).
//
// On non-RDNA, CUDA, or CPU-EMU builds every RDNA entry degrades gracefully to
// exact portable fallback kernels without failing compilation or tests.

#include "q4g_rdna_h41i.h"
#include "q4_gpu.h"
#include "q4k_hy4.h"
#include "q4k_hy4_amd.h"
#include "q4k_mma_amd.h"
#include "q4k_nc_amd.h"
#include "q4k_w8.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

namespace {

thread_local maya::rdna_h41i::RdnaLaunchHints g_tl_hints{};

// Exact portable fallback for hy4_moe_down_i8 (used on --repeatable, CUDA, non-RDNA, CPU-EMU).
template <int NT, uint32_t TYPE>
__global__ void Q4_CUDA_LB(NT, 4) q4g_h41i_hy4_down_exact_entry(const q4_wdesc w_d,
                                                                const float * act,
                                                                const int32_t * sel_idx,
                                                                const float * wts,
                                                                float * out,
                                                                int32_t T,
                                                                int32_t top_k,
                                                                int32_t n_expert) {
    const q4_item it;
    const int t = it.by();
    if (t >= T || top_k <= 0) return;
    const int r    = it.bx() * 16 + q4_group16(it);
    const int lane = q4_lane16(it);
    const bool on  = (r < w_d.n_out);
    float total    = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const size_t slot = (size_t) t * (size_t) top_k + (size_t) k;
        const int    e    = sel_idx[slot];
        const uint8_t * const base = (e >= 0 && e < n_expert) ? q4d_expert(w_d, e) : nullptr;
        const bool            ok   = on && (base != nullptr);
        const uint8_t * const row  = ok ? (base + (uint64_t) r * w_d.row_bytes) : nullptr;
        const float * const   xk   = act + slot * (size_t) w_d.n_in;
        const float           acc  = q4k_hy4_row_dot16<TYPE>(lane, row, ok ? w_d.n_in : 0, xk);
        const float           v    = q4_sum16(it, acc) * w_d.scale;
        if (ok && lane == 0) {
            total = q4_fma(wts[slot], v, total);
        }
    }
    if (on && lane == 0) {
        out[(size_t) t * (size_t) w_d.n_out + (size_t) r] = total;
    }
}

// Portable fallback for fused Nano router + Q8_1 quantizer (non-HIP / CPU-EMU).
template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_h41i_nc_quant_p1_fallback_entry(const float * x_act,
                                                                          int32_t * q_out,
                                                                          float * d_out,
                                                                          float * s_out,
                                                                          int32_t T,
                                                                          int32_t n_in) {
    const q4_item it;
    const int32_t t = it.bx();
    if (t >= T || n_in <= 0 || (n_in & 31) != 0) return;
    const int32_t nb   = n_in >> 5;
    const float * xrow = x_act + (size_t) t * (size_t) n_in;
    int32_t *     qrow = q_out + (size_t) t * (size_t) nb * 8u;
    float *       drow = d_out + (size_t) t * (size_t) nb;
    float *       srow = (s_out != nullptr) ? (s_out + (size_t) t * (size_t) nb) : nullptr;
    for (int32_t u = it.tid(); u < nb; u += NT) {
        const float * xb = xrow + (size_t) u * 32u;
        float    amax = 0.0f;
        uint32_t bad  = 0u;
        for (int i = 0; i < 32; ++i) {
            const float v = q4_q8_finite_or_zero(xb[i], bad);
            amax = q4_max(amax, q4_fabsf(v));
        }
        float d = 0.0f, inv = 0.0f;
        q4_q8_block_scale(amax, bad, d, inv);
        int sum_q = 0;
        for (int m = 0; m < 8; ++m) {
            uint32_t wh = 0u;
            for (int k = 0; k < 4; ++k) {
                uint32_t dummy = 0u;
                const int q = q4_q8_quant_val(q4_q8_finite_or_zero(xb[4 * m + k], dummy), amax, d, inv);
                sum_q += q;
                wh |= ((uint32_t) (q & 0xff)) << (8 * k);
            }
            qrow[8 * u + m] = (int32_t) wh;
        }
        drow[u] = d;
        if (srow != nullptr) srow[u] = (float) sum_q;
    }
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

__global__ void __launch_bounds__(256, 4) q4g_h41i_hy4_moe_gu_t1_iq2xxs_rdna_entry(const q4a_hy4 a) {
    q4k_hy4_moe_gu_t1_iq2xxs_rdna_body<256>(q4_item(), a);
}

template <int NT, uint32_t TYPE, bool GROUPED = (TYPE == q4::T_IQ2_XXS), int MAX_NB = 128>
__global__ void __launch_bounds__(NT, (!GROUPED && MAX_NB == 64) ? 4 : 3) q4g_h41i_hy4_moe_gu_rdna_entry(const q4a_hy4 a) {
    q4k_hy4_moe_gu_clamp_rdna_body<NT, TYPE, GROUPED, MAX_NB>(q4_item(), a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_h41i_hy4_moe_down_rdna_entry(const q4a_hy4_down_rdna a) {
    q4k_hy4_moe_down_i8_rdna_body<NT, TYPE>(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4g_h41i_hy4_mla_window_wmma_entry(const q4a_hy4 a) {
    q4k_hy4_mla_window_wmma_rdna_body(q4_item(), a);
}

template <int KV_FMT>
__global__ void __launch_bounds__(256, 2) q4g_h41i_hy4_mla_window_heads16_wmma_entry(const q4a_hy4 a) {
    q4k_hy4_mla_window_heads16_wmma_rdna_body<KV_FMT>(q4_item(), a);
}

template <int KV_FMT>
__global__ void __launch_bounds__(256, 2) q4g_h41i_hy4_mla_indexed_wmma_entry(const q4a_hy4 a) {
    q4k_hy4_mla_indexed_wmma_rdna_body<KV_FMT>(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4g_h41i_hy4_mla_splitkv_entry(const q4a_hy4 a) {
    q4k_hy4_mla_attn_splitkv_rdna_body(q4_item(), a);
}

template <uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(256) q4g_h41i_hy4_head_mm_wmma_128_entry(const q4a_hy4 a) {
    q4k_hy4_head_mm_wmma_128_rdna_body<TYPE>(q4_item(), a);
}

template <uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(256) q4g_h41i_hy4_head_mm_wmma_entry(const q4a_hy4 a) {
    q4k_hy4_head_mm_wmma_rdna_body<TYPE>(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4g_h41i_hy4_hc_pre_rdna_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_hc_pre_rdna_body<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4g_h41i_hy4_hc_post_norm_rdna_entry(const q4a_hy4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_hy4_hc_post_norm_rdna_body<256>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(256) q4g_h41i_ds4_woa_quant_q8p1_rdna_entry(
    const float * x, float * q8_out, int32_t n_in, int32_t OG, int32_t T, int32_t q8_stride_f) {
    q4k_ds4_woa_quant_q8p1_rdna_body<256>(q4_item(), x, q8_out, n_in, OG, T, q8_stride_f);
}

__global__ void Q4_LAUNCH_BOUNDS(64) q4g_h41i_ds4_woa_q6k_r4_rdna_entry(
    const q4_wdesc w, const float * q8_in, float * out, int32_t OG, int32_t OL, int32_t T, int32_t q8_stride_f) {
    q4k_ds4_woa_q6k_r4_rdna_body<64>(q4_item(), w, q8_in, out, OG, OL, T, q8_stride_f);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_h41i_nc_coherent_handshake_entry(const q4a_nc_coherent_handshake a) {
    q4k_nc_coherent_handshake_body<NT>(q4_item(), a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_h41i_nc_route_quant_entry(const q4a_nc_route_quant a) {
    q4k_nc_route_quant_rdna_body<NT>(q4_item(), a);
}

template <int NT>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_h41i_nc_gdp_step_rdna_entry(const q4a_nc a) {
    q4k_nc_gdp_step_rdna_body<NT>(q4_item(), a);
}

template <int NT, uint32_t TYPE>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_h41i_nc_moe_w2_rdna_entry(const q4a_nc a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_nc_moe_w2_accum_rdna_body<NT, TYPE>(q4_item(), lds, a);
}

struct DeviceArchCache {
    std::atomic<int8_t> rdna_wmma[64]    = {};
    std::atomic<int8_t> rdna4[64]        = {};
    std::atomic<int8_t> coherent_apu[64] = {};

    void probe_locked(int dev) {
        if (dev < 0 || dev >= 64) return;
        q4g_device_prop_t p{};
        bool is_wmma = false;
        bool is_r4   = false;
        bool is_apu  = false;
        if (Q4G(GetDeviceProperties)(&p, dev) == Q4G(Success)) {
            is_wmma = (p.warpSize == 32) && q4k_wmma_amd_arch(p.gcnArchName);
            is_r4   = (p.warpSize == 32) && q4k_amd_arch_prefix(p.gcnArchName, "gfx12");
            is_apu  = (p.integrated != 0);
        } else {
            (void) Q4G(GetLastError)();
        }
        rdna_wmma[dev].store(is_wmma ? 2 : 1, std::memory_order_release);
        rdna4[dev].store(is_r4 ? 2 : 1, std::memory_order_release);
        coherent_apu[dev].store(is_apu ? 2 : 1, std::memory_order_release);
    }

    bool query_wmma(int dev) {
        if (dev < 0 || dev >= 64) return false;
        int8_t v = rdna_wmma[dev].load(std::memory_order_acquire);
        if (v == 0) { probe_locked(dev); v = rdna_wmma[dev].load(std::memory_order_acquire); }
        return v == 2;
    }

    bool query_rdna4(int dev) {
        if (dev < 0 || dev >= 64) return false;
        int8_t v = rdna4[dev].load(std::memory_order_acquire);
        if (v == 0) { probe_locked(dev); v = rdna4[dev].load(std::memory_order_acquire); }
        return v == 2;
    }

    bool query_apu(int dev) {
        if (dev < 0 || dev >= 64) return false;
        int8_t v = coherent_apu[dev].load(std::memory_order_acquire);
        if (v == 0) { probe_locked(dev); v = coherent_apu[dev].load(std::memory_order_acquire); }
        return v == 2;
    }
};

DeviceArchCache g_arch_cache;

bool current_device_is_rdna_wmma() noexcept {
    int dev = -1;
    if (Q4G(GetDevice)(&dev) != Q4G(Success)) {
        (void) Q4G(GetLastError)();
        return false;
    }
    return g_arch_cache.query_wmma(dev);
}

#endif  // defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)

}  // namespace

namespace maya::rdna_h41i {

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_h41i_check_ik2();
#endif

bool is_rdna_wmma_device() noexcept {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    return current_device_is_rdna_wmma();
#else
    return false;
#endif
}

void set_launch_hints(const RdnaLaunchHints & h) noexcept {
    g_tl_hints = h;
}

RdnaLaunchHints get_launch_hints(const void * stream) noexcept {
    if (g_tl_hints.stream == stream && stream != nullptr) {
        return g_tl_hints;
    }
    RdnaLaunchHints empty{};
    return empty;
}

bool device_is_rdna_wmma(int device_id) noexcept {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    return g_arch_cache.query_wmma(device_id);
#else
    (void) device_id;
    return false;
#endif
}

bool device_is_rdna4(int device_id) noexcept {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    return g_arch_cache.query_rdna4(device_id);
#else
    (void) device_id;
    return false;
#endif
}

bool device_is_coherent_apu(int device_id) noexcept {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    return g_arch_cache.query_apu(device_id);
#else
    (void) device_id;
    return false;
#endif
}

void q4g_h41i_check() {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4g_h41i_hy4_mla_window_wmma_entry, 256, "q4g_h41i_hy4_mla_window_wmma<256>");
    q4g_check_kernel(&q4g_h41i_hy4_mla_window_heads16_wmma_entry<0>, 256, "q4g_h41i_hy4_mla_window_heads16_wmma<0>");
    q4g_check_kernel(&q4g_h41i_hy4_mla_window_heads16_wmma_entry<1>, 256, "q4g_h41i_hy4_mla_window_heads16_wmma<1>");
    q4g_check_kernel(&q4g_h41i_hy4_mla_window_heads16_wmma_entry<3>, 256, "q4g_h41i_hy4_mla_window_heads16_wmma<3>");
    q4g_check_kernel(&q4g_h41i_hy4_mla_indexed_wmma_entry<0>, 256, "q4g_h41i_hy4_mla_indexed_wmma<0>");
    q4g_check_kernel(&q4g_h41i_hy4_mla_indexed_wmma_entry<1>, 256, "q4g_h41i_hy4_mla_indexed_wmma<1>");
    q4g_check_kernel(&q4g_h41i_hy4_mla_indexed_wmma_entry<3>, 256, "q4g_h41i_hy4_mla_indexed_wmma<3>");
    q4g_check_kernel(&q4g_h41i_hy4_mla_splitkv_entry, 256, "q4g_h41i_hy4_mla_splitkv<256>");
    q4g_check_kernel(&q4g_h41i_hy4_head_mm_wmma_entry<q4::T_Q8_0>, 256, "q4g_h41i_hy4_head_mm_wmma<Q8_0>");
    q4g_check_kernel(&q4g_h41i_hy4_head_mm_wmma_entry<q4::T_Q6_K>, 256, "q4g_h41i_hy4_head_mm_wmma<Q6_K>");
    q4g_check_kernel(&q4g_h41i_hy4_head_mm_wmma_128_entry<q4::T_Q8_0>, 256, "q4g_h41i_hy4_head_mm_wmma_128<Q8_0>");
    q4g_check_kernel(&q4g_h41i_hy4_head_mm_wmma_128_entry<q4::T_Q6_K>, 256, "q4g_h41i_hy4_head_mm_wmma_128<Q6_K>");
    q4g_check_kernel(&q4g_h41i_hy4_hc_pre_rdna_entry, 256, "q4g_h41i_hy4_hc_pre_rdna<256>");
    q4g_check_kernel(&q4g_h41i_hy4_hc_post_norm_rdna_entry, 256, "q4g_h41i_hy4_hc_post_norm_rdna<256>");
    q4g_check_kernel(&q4g_h41i_ds4_woa_quant_q8p1_rdna_entry, 256, "q4g_h41i_ds4_woa_quant_q8p1_rdna<256>");
    q4g_check_kernel(&q4g_h41i_ds4_woa_q6k_r4_rdna_entry, 64, "q4g_h41i_ds4_woa_q6k_r4_rdna<64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_t1_iq2xxs_rdna_entry, 256, "q4g_h41i_hy4_moe_gu_t1_iq2xxs_rdna<256>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q4_0>, 256, "q4g_h41i_hy4_moe_gu_rdna<Q4_0>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q4_0, false, 64>, 256, "q4g_h41i_hy4_moe_gu_rdna<Q4_0,64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q8_0>, 256, "q4g_h41i_hy4_moe_gu_rdna<Q8_0>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q8_0, false, 64>, 256, "q4g_h41i_hy4_moe_gu_rdna<Q8_0,64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q4_K, false, 64>, 256, "q4g_h41i_hy4_moe_gu_rdna<Q4_K,64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q6_K, false, 64>, 256, "q4g_h41i_hy4_moe_gu_rdna<Q6_K,64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ4_XS, false, 64>, 256, "q4g_h41i_hy4_moe_gu_rdna<IQ4_XS,64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ1_S, false, 64>, 256, "q4g_h41i_hy4_moe_gu_rdna<IQ1_S,64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ2_XXS>, 256, "q4g_h41i_hy4_moe_gu_rdna<IQ2_XXS>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ2_S, false, 64>, 256, "q4g_h41i_hy4_moe_gu_rdna<IQ2_S,64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ3_XXS>, 256, "q4g_h41i_hy4_moe_gu_rdna<IQ3_XXS>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ3_XXS, false, 64>, 256, "q4g_h41i_hy4_moe_gu_rdna<IQ3_XXS,64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ3_S, false, 64>, 256, "q4g_h41i_hy4_moe_gu_rdna<IQ3_S,64>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_Q8_0>, 256, "q4g_h41i_hy4_moe_down_rdna<Q8_0>");
    q4g_check_kernel(&q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_IQ2_XXS>, 256, "q4g_h41i_hy4_moe_down_rdna<IQ2_XXS>");
    q4g_check_kernel(&q4g_h41i_nc_coherent_handshake_entry<256>, 256, "q4g_h41i_nc_coherent_handshake<256>");
    q4g_check_kernel(&q4g_h41i_nc_route_quant_entry<256>, 256, "q4g_h41i_nc_route_quant<256>");
    q4g_check_kernel(&q4g_h41i_nc_gdp_step_rdna_entry<256>, 256, "q4g_h41i_nc_gdp_step_rdna<256>");
    q4g_check_kernel(&q4g_h41i_nc_moe_w2_rdna_entry<256, q4::T_IQ2_S>, 256, "q4g_h41i_nc_moe_w2_rdna<IQ2_S>");
    q4g_check_kernel(&q4g_h41i_nc_moe_w2_rdna_entry<256, q4::T_IQ3_XXS>, 256, "q4g_h41i_nc_moe_w2_rdna<IQ3_XXS>");
    q4g_check_kernel(&q4g_h41i_nc_moe_w2_rdna_entry<256, q4::T_IQ3_S>, 256, "q4g_h41i_nc_moe_w2_rdna<IQ3_S>");
    q4g_h41i_check_ik2();
#endif
}

namespace {
inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) noexcept {
    if (a != 0ull && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
inline bool spans_overlap_or_wrap(const void * a, uint64_t a_bytes, const void * b, uint64_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0ull || b_bytes == 0ull) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    if (a_bytes > static_cast<uint64_t>(UINTPTR_MAX - a0) ||
        b_bytes > static_cast<uint64_t>(UINTPTR_MAX - b0)) {
        return true;
    }
    const uintptr_t a1 = a0 + static_cast<uintptr_t>(a_bytes);
    const uintptr_t b1 = b0 + static_cast<uintptr_t>(b_bytes);
    return (a0 < b1) && (b0 < a1);
}

inline bool ptr_aligned(const void * p, size_t align) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & (align - 1u)) == 0u;
}
#endif
}  // namespace

bool try_hy4_moe_gu_clamp_rdna(void * stream, const q4a_hy4 & a, bool fast_mode) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!fast_mode || a.mode != 1 || a.T <= 0 || a.top_k <= 0 || a.n_expert <= 0 ||
        a.w_g.n_in <= 0 || a.w_g.n_in > 4096 || (a.w_g.n_in & 31) != 0 ||
        a.w_g.n_out <= 0 || a.w_g.n_in != a.w_u.n_in || a.w_g.n_out != a.w_u.n_out ||
        a.w_g.type != a.w_u.type || a.x == nullptr || a.sel_idx == nullptr || a.out == nullptr ||
        !ptr_aligned(a.x, alignof(float)) || !ptr_aligned(a.sel_idx, alignof(int32_t)) ||
        !ptr_aligned(a.out, alignof(float)) ||
        (a.w_g.data == nullptr && a.w_g.experts == nullptr) ||
        (a.w_u.data == nullptr && a.w_u.experts == nullptr) ||
        !current_device_is_rdna_wmma()) {
        return false;
    }
    const uint64_t min_rb = q4::row_bytes(a.w_g.type, a.w_g.n_in);
    if (min_rb == 0ull || a.w_g.row_bytes < min_rb || a.w_u.row_bytes < min_rb) {
        return false;
    }
    const uint64_t n_out_g = static_cast<uint64_t>(a.w_g.n_out);
    const uint64_t n_out_u = static_cast<uint64_t>(a.w_u.n_out);
    uint64_t min_es_g = 0ull, min_es_u = 0ull;
    if (!checked_mul_u64(n_out_g, a.w_g.row_bytes, min_es_g) ||
        !checked_mul_u64(n_out_u, a.w_u.row_bytes, min_es_u)) {
        return false;
    }
    uint64_t wg_span_b = min_es_g;
    if (a.w_g.experts == nullptr) {
        if ((a.n_expert > 1 || a.w_g.expert_stride != 0ull) && a.w_g.expert_stride < min_es_g) return false;
        if (a.n_expert > 1) {
            uint64_t tail = 0ull;
            if (!checked_mul_u64(static_cast<uint64_t>(a.n_expert - 1), a.w_g.expert_stride, tail) ||
                tail > UINT64_MAX - min_es_g) {
                return false;
            }
            wg_span_b = tail + min_es_g;
        }
    }
    uint64_t wu_span_b = min_es_u;
    if (a.w_u.experts == nullptr) {
        if ((a.n_expert > 1 || a.w_u.expert_stride != 0ull) && a.w_u.expert_stride < min_es_u) return false;
        if (a.n_expert > 1) {
            uint64_t tail = 0ull;
            if (!checked_mul_u64(static_cast<uint64_t>(a.n_expert - 1), a.w_u.expert_stride, tail) ||
                tail > UINT64_MAX - min_es_u) {
                return false;
            }
            wu_span_b = tail + min_es_u;
        }
    }
    uint64_t tk = 0ull, x_el = 0ull, x_b = 0ull, sel_b = 0ull, out_el = 0ull, out_b = 0ull, tbl_b = 0ull;
    if (!checked_mul_u64(static_cast<uint64_t>(a.T), static_cast<uint64_t>(a.top_k), tk) ||
        !checked_mul_u64(static_cast<uint64_t>(a.T), static_cast<uint64_t>(a.w_g.n_in), x_el) ||
        !checked_mul_u64(x_el, sizeof(float), x_b) ||
        !checked_mul_u64(tk, sizeof(int32_t), sel_b) ||
        !checked_mul_u64(tk, n_out_g, out_el) ||
        !checked_mul_u64(out_el, sizeof(float), out_b) ||
        !checked_mul_u64(static_cast<uint64_t>(a.n_expert), sizeof(const uint8_t *), tbl_b)) {
        return false;
    }
    if (spans_overlap_or_wrap(a.out, out_b, a.x, x_b) ||
        spans_overlap_or_wrap(a.out, out_b, a.sel_idx, sel_b) ||
        (a.w_g.experts == nullptr && spans_overlap_or_wrap(a.out, out_b, a.w_g.data, wg_span_b)) ||
        (a.w_u.experts == nullptr && spans_overlap_or_wrap(a.out, out_b, a.w_u.data, wu_span_b)) ||
        (a.w_g.experts != nullptr && spans_overlap_or_wrap(a.out, out_b, a.w_g.experts, tbl_b)) ||
        (a.w_u.experts != nullptr && spans_overlap_or_wrap(a.out, out_b, a.w_u.experts, tbl_b))) {
        return false;
    }
    const uint64_t gx64 = (static_cast<uint64_t>(a.w_g.n_out) + 31ull) / 32ull;
    if (gx64 == 0ull || gx64 > 2147483647ull || static_cast<uint64_t>(a.top_k) > 65535ull ||
        static_cast<uint64_t>(a.T) > 65535ull) {
        return false;
    }
    void (*kf)(const q4a_hy4) = nullptr;
    const bool k256           = ((a.w_g.n_in & 255) == 0);
    const bool nb64           = (a.w_g.n_in <= 2048);
    switch (a.w_g.type) {
        case q4::T_Q4_0:
            kf = nb64 ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q4_0, false, 64>
                      : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q4_0, false, 128>;
            break;
        case q4::T_Q8_0:
            kf = nb64 ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q8_0, false, 64>
                      : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q8_0, false, 128>;
            break;
        case q4::T_Q4_K:
            if (k256) {
                kf = nb64 ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q4_K, false, 64>
                          : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q4_K, false, 128>;
            }
            break;
        case q4::T_Q6_K:
            if (k256) {
                kf = nb64 ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q6_K, false, 64>
                          : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_Q6_K, false, 128>;
            }
            break;
        case q4::T_IQ4_XS:
            if (k256) {
                kf = (a.T > 1 && a.T <= 16 && a.top_k <= 16 && nb64)
                         ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ4_XS, true, 128>
                         : (nb64 ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ4_XS, false, 64>
                                 : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ4_XS, false, 128>);
            }
            break;
        case q4::T_IQ1_S:
            if (k256) {
                kf = nb64 ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ1_S, false, 64>
                          : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ1_S, false, 128>;
            }
            break;
        case q4::T_IQ2_XXS:
            if (k256) {
                kf = (a.T == 1 && nb64) ? &q4g_h41i_hy4_moe_gu_t1_iq2xxs_rdna_entry
                                        : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ2_XXS>;
            }
            break;
        case q4::T_IQ2_S:
            if (k256) {
                kf = (a.T > 1 && a.T <= 16 && a.top_k <= 16 && nb64)
                         ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ2_S, true, 128>
                         : (nb64 ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ2_S, false, 64>
                                 : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ2_S, false, 128>);
            }
            break;
        case q4::T_IQ3_XXS:
            if (k256) {
                kf = nb64 ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ3_XXS, false, 64>
                          : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ3_XXS, false, 128>;
            }
            break;
        case q4::T_IQ3_S:
            if (k256) {
                kf = nb64 ? &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ3_S, false, 64>
                          : &q4g_h41i_hy4_moe_gu_rdna_entry<256, q4::T_IQ3_S, false, 128>;
            }
            break;
        default: break;
    }
    if (kf == nullptr) return false;
    const uint64_t launch_gx = (kf == &q4g_h41i_hy4_moe_gu_t1_iq2xxs_rdna_entry)
                                   ? ((static_cast<uint64_t>(a.w_g.n_out) + 63ull) / 64ull)
                                   : gx64;
    Q4_LAUNCH(kf, dim3(static_cast<unsigned>(launch_gx), static_cast<unsigned>(a.top_k), static_cast<unsigned>(a.T)),
              dim3(256u), 0u, reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream;
    (void) a;
    (void) fast_mode;
    return false;
#endif
}

void hy4_moe_down_i8(int device_id, void * stream, const q4_wdesc & w_down,
                     const float * d_act, const int32_t * d_sel_idx, const float * d_wts,
                     float * d_out, int32_t T, int32_t top_k, int32_t n_expert, bool fast_mode) {
    if (T <= 0 || top_k <= 0 || w_down.n_in <= 0 || w_down.n_out <= 0) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (fast_mode && (w_down.n_in & 31) == 0 && w_down.n_in <= 4096 && device_is_rdna_wmma(device_id)) {
        void (*kf)(const q4a_hy4_down_rdna) = nullptr;
        const bool k256 = ((w_down.n_in & 255) == 0);
        switch (w_down.type) {
            case q4::T_Q4_0:    kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_Q4_0>; break;
            case q4::T_Q8_0:    kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_Q8_0>; break;
            case q4::T_Q4_K:    if (k256) kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_Q4_K>; break;
            case q4::T_Q6_K:    if (k256) kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_Q6_K>; break;
            case q4::T_IQ4_XS:  if (k256) kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_IQ4_XS>; break;
            case q4::T_IQ1_S:   if (k256) kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_IQ1_S>; break;
            case q4::T_IQ2_XXS: if (k256) kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_IQ2_XXS>; break;
            case q4::T_IQ2_S:   if (k256) kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_IQ2_S>; break;
            case q4::T_IQ3_XXS: if (k256) kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_IQ3_XXS>; break;
            case q4::T_IQ3_S:   if (k256) kf = &q4g_h41i_hy4_moe_down_rdna_entry<256, q4::T_IQ3_S>; break;
            default: break;
        }
        if (kf != nullptr) {
            q4a_hy4_down_rdna pa{};
            pa.w_d      = w_down;
            pa.act      = d_act;
            pa.sel_idx  = d_sel_idx;
            pa.wts      = d_wts;
            pa.out      = d_out;
            pa.T        = T;
            pa.top_k    = top_k;
            pa.n_expert = n_expert;
            const unsigned gx = (unsigned) ((w_down.n_out + 7) / 8);
            Q4_LAUNCH(kf, dim3(gx, (unsigned) T, 1u), dim3(256u), 0u, s, pa);
            Q4G_CHECK(Q4G(GetLastError)());
            return;
        }
    }
#else
    (void) fast_mode;
#endif
    void (*ke)(const q4_wdesc, const float *, const int32_t *, const float *, float *, int32_t, int32_t, int32_t) =
        nullptr;
    switch (w_down.type) {
#define Q4H41I_DN_CASE(T)                                                                                     \
    case q4::T_##T:                                                                                           \
        ke = &q4g_h41i_hy4_down_exact_entry<256, q4::T_##T>;                                                  \
        break;
        Q4_WTYPES(Q4H41I_DN_CASE)
#undef Q4H41I_DN_CASE
        default:
            throw std::invalid_argument("hy4_moe_down_i8: unsupported weight type " + std::to_string(w_down.type));
    }
    const unsigned gx = (unsigned) ((w_down.n_out + 15) / 16);
    Q4_LAUNCH(ke, dim3(gx, (unsigned) T, 1u), dim3(256u), 0u, s, w_down, d_act, d_sel_idx, d_wts, d_out, T, top_k,
              n_expert);
    Q4G_CHECK(Q4G(GetLastError)());
}

namespace {
std::atomic<uint64_t> g_ds4_woa_attempts{0};
std::atomic<uint64_t> g_ds4_woa_submissions{0};
std::atomic<uint64_t> g_ds4_woa_refusals{0};
std::atomic<uint64_t> g_ds4_woa_launch_ok{0};
std::atomic<uint64_t> g_ds4_woa_fallbacks{0};
}  // namespace

Ds4WoaCounters ds4_woa_counters() noexcept {
    Ds4WoaCounters c{};
    c.attempts    = g_ds4_woa_attempts.load(std::memory_order_relaxed);
    c.submissions = g_ds4_woa_submissions.load(std::memory_order_relaxed);
    c.refusals    = g_ds4_woa_refusals.load(std::memory_order_relaxed);
    c.launch_ok   = g_ds4_woa_launch_ok.load(std::memory_order_relaxed);
    c.fallbacks   = g_ds4_woa_fallbacks.load(std::memory_order_relaxed);
    return c;
}

void ds4_woa_counters_reset() noexcept {
    g_ds4_woa_attempts.store(0u, std::memory_order_relaxed);
    g_ds4_woa_submissions.store(0u, std::memory_order_relaxed);
    g_ds4_woa_refusals.store(0u, std::memory_order_relaxed);
    g_ds4_woa_launch_ok.store(0u, std::memory_order_relaxed);
    g_ds4_woa_fallbacks.store(0u, std::memory_order_relaxed);
}

void ds4_woa_record_fallback() noexcept {
    g_ds4_woa_fallbacks.fetch_add(1u, std::memory_order_relaxed);
}

bool try_hy4_hc_pre_rdna(void * stream, const q4a_hy4 & a, bool fast_mode) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!fast_mode || a.mode != 1 || a.T <= 0 || a.HC < 1 || a.HC > 8 || a.E <= 0 || (a.E & 3) != 0 ||
        (a.E >> 2) > 4 * 256 || a.x == nullptr || a.x2 == nullptr || a.x3 == nullptr || a.x4 == nullptr ||
        a.out == nullptr || a.out2 == nullptr || (((uintptr_t) a.out) & 15u) != 0u ||
        !current_device_is_rdna_wmma()) {
        return false;
    }
    const size_t red_lds = (size_t) Q4_RED_FLOATS(256) * sizeof(float);
    const size_t lds     = q4a_lds_step(red_lds, 8u * sizeof(float));
    Q4_LAUNCH((&q4g_h41i_hy4_hc_pre_rdna_entry), dim3((unsigned) a.T), dim3(256u), lds,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream; (void) a; (void) fast_mode;
    return false;
#endif
}

bool try_hy4_hc_post_norm_rdna(void * stream, const q4a_hy4 & a, bool fast_mode) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!fast_mode || a.T <= 0 || a.HC < 1 || a.HC > 8 || a.E <= 0 || (a.E & 3) != 0 ||
        (a.E >> 2) > 4 * 256 || a.x == nullptr || a.x2 == nullptr || a.out == nullptr ||
        (((uintptr_t) a.out) & 15u) != 0u || !current_device_is_rdna_wmma()) {
        return false;
    }
    const size_t red_lds = (size_t) Q4_RED_FLOATS(256) * sizeof(float);
    Q4_LAUNCH((&q4g_h41i_hy4_hc_post_norm_rdna_entry), dim3((unsigned) a.T), dim3(256u), red_lds,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream; (void) a; (void) fast_mode;
    return false;
#endif
}

bool ds4_woa_q6k_q8_scratch_bytes(int32_t T, int32_t OG, int32_t n_in,
                                  uint64_t & need_floats_out, uint64_t & need_bytes_out) noexcept {
    need_floats_out = 0ull;
    need_bytes_out  = 0ull;
    if (T < 1 || OG < 1 || n_in < 256 || n_in > 8192 || (n_in & 255) != 0) {
        return false;
    }
    const uint64_t q8_stride64 = static_cast<uint64_t>(n_in >> 2) + static_cast<uint64_t>(n_in >> 5);
    uint64_t t_og = 0ull, need_f = 0ull, need_b = 0ull;
    if (q8_stride64 == 0ull ||
        !checked_mul_u64(static_cast<uint64_t>(T), static_cast<uint64_t>(OG), t_og) ||
        !checked_mul_u64(t_og, q8_stride64, need_f) ||
        !checked_mul_u64(need_f, sizeof(float), need_b)) {
        return false;
    }
    need_floats_out = need_f;
    need_bytes_out  = need_b;
    return true;
}

bool try_ds4_woa_q6k_rdna(void * stream, bool arch_ok, bool fast_mode, const q4_wdesc & w, const float * x,
                          float * q8_scratch, size_t q8_cap_floats, float * out, int32_t OG, int32_t OL,
                          int32_t T, int32_t total_rows) {
    g_ds4_woa_attempts.fetch_add(1u, std::memory_order_relaxed);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    auto refuse = []() noexcept -> bool {
        g_ds4_woa_refusals.fetch_add(1u, std::memory_order_relaxed);
        return false;
    };
    if (!fast_mode || !arch_ok || !current_device_is_rdna_wmma()) {
        return refuse();
    }
    if (w.type != q4::T_Q6_K || w.data == nullptr || x == nullptr || q8_scratch == nullptr || out == nullptr ||
        !ptr_aligned(x, alignof(float)) || !ptr_aligned(q8_scratch, alignof(float)) || !ptr_aligned(out, alignof(float)) ||
        T < 1 || T >= 32 || OG <= 1 || OL <= 0 || total_rows <= 0 ||
        w.n_in < 256 || w.n_in > 8192 || (w.n_in & 255) != 0 || w.n_out != OL) {
        return refuse();
    }
    const uint64_t og64 = static_cast<uint64_t>(OG);
    const uint64_t ol64 = static_cast<uint64_t>(OL);
    const uint64_t t64  = static_cast<uint64_t>(T);
    uint64_t og_ol = 0ull;
    if (!checked_mul_u64(og64, ol64, og_ol) || static_cast<uint64_t>(total_rows) != og_ol) {
        return refuse();
    }
    const uint64_t min_rb = 210ull * static_cast<uint64_t>(w.n_in >> 8);
    if (w.row_bytes < min_rb) {
        return refuse();
    }
    uint64_t min_es = 0ull;
    if (!checked_mul_u64(ol64, w.row_bytes, min_es) || w.expert_stride < min_es) {
        return refuse();
    }
    uint64_t w_span_b = 0ull, t_og = 0ull, x_elems = 0ull, x_bytes = 0ull, out_elems = 0ull, out_bytes = 0ull;
    const uint64_t q8_stride64 = static_cast<uint64_t>(w.n_in >> 2) + static_cast<uint64_t>(w.n_in >> 5);
    uint64_t need_q8 = 0ull, q8_bytes = 0ull, cap_bytes = 0ull;
    if (!ds4_woa_q6k_q8_scratch_bytes(T, OG, w.n_in, need_q8, q8_bytes) ||
        !checked_mul_u64(static_cast<uint64_t>(q8_cap_floats), sizeof(float), cap_bytes) ||
        !checked_mul_u64(og64 - 1ull, w.expert_stride, w_span_b) || w_span_b > UINT64_MAX - min_es ||
        !checked_mul_u64(t64, og64, t_og) ||
        !checked_mul_u64(t_og, static_cast<uint64_t>(w.n_in), x_elems) ||
        !checked_mul_u64(x_elems, sizeof(float), x_bytes) ||
        !checked_mul_u64(t64, og_ol, out_elems) ||
        !checked_mul_u64(out_elems, sizeof(float), out_bytes)) {
        return refuse();
    }
    w_span_b += min_es;
    if (q8_stride64 == 0ull || q8_cap_floats < need_q8 || cap_bytes < q8_bytes) {
        return refuse();
    }
    if (spans_overlap_or_wrap(out, out_bytes, x, x_bytes) ||
        spans_overlap_or_wrap(out, out_bytes, q8_scratch, q8_bytes) ||
        spans_overlap_or_wrap(out, out_bytes, w.data, w_span_b) ||
        spans_overlap_or_wrap(q8_scratch, q8_bytes, x, x_bytes) ||
        spans_overlap_or_wrap(q8_scratch, q8_bytes, w.data, w_span_b)) {
        return refuse();
    }
    const uint64_t gx64 = (ol64 + 31ull) / 32ull;
    if (gx64 == 0ull || gx64 > 2147483647ull || og64 > 65535ull || t64 > 65535ull) {
        return refuse();
    }

    const int32_t q8_stride_f = static_cast<int32_t>(q8_stride64);
    q4g_stream_t  s           = reinterpret_cast<q4g_stream_t>(stream);
    g_ds4_woa_submissions.fetch_add(1u, std::memory_order_relaxed);
    Q4_LAUNCH((&q4g_h41i_ds4_woa_quant_q8p1_rdna_entry),
              dim3(static_cast<unsigned>(og64), static_cast<unsigned>(t64), 1u), dim3(256u), 0u, s,
              x, q8_scratch, w.n_in, OG, T, q8_stride_f);
    Q4G_CHECK(Q4G(GetLastError)());
    Q4_LAUNCH((&q4g_h41i_ds4_woa_q6k_r4_rdna_entry),
              dim3(static_cast<unsigned>(gx64), static_cast<unsigned>(og64), static_cast<unsigned>(t64)),
              dim3(64u), 0u, s, w, q8_scratch, out, OG, OL, T, q8_stride_f);
    Q4G_CHECK(Q4G(GetLastError)());
    g_ds4_woa_launch_ok.fetch_add(1u, std::memory_order_relaxed);
    return true;
#else
    (void) stream; (void) arch_ok; (void) fast_mode; (void) w; (void) x; (void) q8_scratch;
    (void) q8_cap_floats; (void) out; (void) OG; (void) OL; (void) T; (void) total_rows;
    g_ds4_woa_refusals.fetch_add(1u, std::memory_order_relaxed);
    return false;
#endif
}

bool try_hy4_head_mm_wmma_rdna(void * stream, const q4a_hy4 & a, bool fast_mode) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!fast_mode || a.mode != 1 || a.T < 16 || a.H <= 0 || a.w_g.n_in <= 0 || a.w_g.n_out <= 0 ||
        (a.w_g.n_in & 15) != 0 || a.w_g.data == nullptr || a.x == nullptr || a.out == nullptr ||
        !ptr_aligned(a.x, alignof(float)) || !ptr_aligned(a.out, alignof(float)) ||
        a.ldx_h < a.w_g.n_in || a.ldy_h < a.w_g.n_out || !current_device_is_rdna_wmma()) {
        return false;
    }
    const uint64_t min_rb = q4::row_bytes(a.w_g.type, a.w_g.n_in);
    if (min_rb == 0ull || a.w_g.row_bytes < min_rb) {
        return false;
    }
    uint64_t min_es = 0ull, w_span_b = 0ull, th = 0ull, x_elems = 0ull, x_bytes = 0ull, y_elems = 0ull, y_bytes = 0ull;
    if (!checked_mul_u64(static_cast<uint64_t>(a.w_g.n_out), a.w_g.row_bytes, min_es)) {
        return false;
    }
    if (a.H > 1) {
        if (a.w_g.expert_stride < min_es ||
            !checked_mul_u64(static_cast<uint64_t>(a.H - 1), a.w_g.expert_stride, w_span_b) ||
            w_span_b > UINT64_MAX - min_es) {
            return false;
        }
        w_span_b += min_es;
    } else {
        w_span_b = min_es;
    }
    if (!checked_mul_u64(static_cast<uint64_t>(a.T), static_cast<uint64_t>(a.H), th) ||
        !checked_mul_u64(th, static_cast<uint64_t>(a.ldx_h), x_elems) ||
        !checked_mul_u64(x_elems, sizeof(float), x_bytes) ||
        !checked_mul_u64(th, static_cast<uint64_t>(a.ldy_h), y_elems) ||
        !checked_mul_u64(y_elems, sizeof(float), y_bytes) ||
        spans_overlap_or_wrap(a.out, y_bytes, a.x, x_bytes) ||
        spans_overlap_or_wrap(a.out, y_bytes, a.w_g.data, w_span_b)) {
        return false;
    }
    const uint64_t gy64 = (static_cast<uint64_t>(a.T) + 127ull) / 128ull;
    const uint64_t gz64 = static_cast<uint64_t>(a.H);
    if (gy64 == 0ull || gy64 > 65535ull || gz64 > 65535ull) {
        return false;
    }
    if (a.w_g.n_out >= 128 && (a.w_g.n_in & 31) == 0 &&
        (a.w_g.type == q4::T_Q8_0 || (a.w_g.type == q4::T_Q6_K && (a.w_g.n_in & 255) == 0))) {
        const uint64_t gx64 = (static_cast<uint64_t>(a.w_g.n_out) + 127ull) / 128ull;
        if (gx64 == 0ull || gx64 > 2147483647ull) return false;
        void (*k128)(const q4a_hy4) = (a.w_g.type == q4::T_Q8_0)
                                          ? &q4g_h41i_hy4_head_mm_wmma_128_entry<q4::T_Q8_0>
                                          : &q4g_h41i_hy4_head_mm_wmma_128_entry<q4::T_Q6_K>;
        Q4_LAUNCH(k128,
                  dim3(static_cast<unsigned>(gx64), static_cast<unsigned>(gy64), static_cast<unsigned>(gz64)),
                  dim3(256u), 0u, reinterpret_cast<q4g_stream_t>(stream), a);
        Q4G_CHECK(Q4G(GetLastError)());
        return true;
    }
    void (*k)(const q4a_hy4) = nullptr;
    switch (a.w_g.type) {
        case q4::T_Q8_0: k = &q4g_h41i_hy4_head_mm_wmma_entry<q4::T_Q8_0>; break;
        case q4::T_Q6_K: if ((a.w_g.n_in & 255) == 0) k = &q4g_h41i_hy4_head_mm_wmma_entry<q4::T_Q6_K>; break;
        case q4::T_Q4_K: if ((a.w_g.n_in & 255) == 0) k = &q4g_h41i_hy4_head_mm_wmma_entry<q4::T_Q4_K>; break;
        case q4::T_F16:  k = &q4g_h41i_hy4_head_mm_wmma_entry<q4::T_F16>; break;
        case q4::T_F32:  k = &q4g_h41i_hy4_head_mm_wmma_entry<q4::T_F32>; break;
        default: break;
    }
    if (k == nullptr) return false;
    const uint64_t gx64 = (static_cast<uint64_t>(a.w_g.n_out) + 63ull) / 64ull;
    if (gx64 == 0ull || gx64 > 2147483647ull) return false;
    Q4_LAUNCH(k, dim3(static_cast<unsigned>(gx64), static_cast<unsigned>(gy64), static_cast<unsigned>(gz64)),
              dim3(256u), 0u, reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream;
    (void) a;
    (void) fast_mode;
    return false;
#endif
}

bool try_hy4_mla_attn_rdna(void * stream, const q4a_hy4 & a, bool allow_fast, bool prompt_fast) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!allow_fast || a.H <= 0 || a.T <= 0 || a.KL != 512 || a.ROT < 0 || a.ROT > 64 || a.kv_cap <= 0 ||
        (a.kv_fmt != 0 && a.kv_fmt != 1 && a.kv_fmt != 3) || (a.mode != 0 && a.mode != 1 && a.mode != 2) ||
        !current_device_is_rdna_wmma()) {
        return false;
    }
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
    // One-pass RDNA WMMA sliding-window prefill (BQ=16) for mode == 0 (SWA), T > 16, F32/F16/Q8 KV.
    if (prompt_fast && a.mode == 0 && a.T > 16 &&
        (a.d_pos != nullptr || (a.pos0 >= 0 && (int64_t) a.pos0 + (int64_t) a.T <= (int64_t) a.kv_cap))) {
        const uint64_t gy64 = (static_cast<uint64_t>(a.T) + 15ull) / 16ull;
        if (gy64 > 0ull && gy64 <= 65535ull && static_cast<uint64_t>(a.H) <= 2147483647ull) {
            Q4_LAUNCH(q4g_h41i_hy4_mla_window_wmma_entry,
                      dim3(static_cast<unsigned>(a.H), static_cast<unsigned>(gy64), 1u), dim3(256u), 0u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return true;
        }
    }
    // One-pass 16-head shared-KV RDNA WMMA for window/SWA decode (T=1..3) and DFly2.1 verify (T<=16)
    // as well as mode==2: shares each 16-key KV load across 16 heads with exact per-token spans so T=1
    // decode and T=2..16 verify stay bit-identical.
    if ((a.mode == 0 || a.mode == 2) && a.H >= 8) {
        const uint64_t gx64 = (static_cast<uint64_t>(a.H) + 15ull) / 16ull;
        if (gx64 > 0ull && gx64 <= 2147483647ull && static_cast<uint64_t>(a.T) <= 65535ull) {
            auto k = (a.kv_fmt == 1) ? &q4g_h41i_hy4_mla_window_heads16_wmma_entry<1>
                                     : ((a.kv_fmt == 3) ? &q4g_h41i_hy4_mla_window_heads16_wmma_entry<3>
                                                        : &q4g_h41i_hy4_mla_window_heads16_wmma_entry<0>);
            Q4_LAUNCH(k, dim3(static_cast<unsigned>(gx64), static_cast<unsigned>(a.T), 1u), dim3(256u), 0u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return true;
        }
    }
    // One-pass 16-head shared-KV RDNA WMMA for indexed layers (mode == 1) across ALL T >= 1
    // (T=1..3 decode, T=2..16 DFly2.1 verify windows, and T > 16 prefill) with F32/F16/Q8 KV.
    if (a.mode == 1 && a.sel_idx != nullptr && a.sel_nk != nullptr && (a.H >= 8 || (prompt_fast && a.T > 16))) {
        const uint64_t gx64 = (static_cast<uint64_t>(a.H) + 15ull) / 16ull;
        if (gx64 > 0ull && gx64 <= 2147483647ull && static_cast<uint64_t>(a.T) <= 65535ull) {
            auto k = (a.kv_fmt == 1) ? &q4g_h41i_hy4_mla_indexed_wmma_entry<1>
                                     : ((a.kv_fmt == 3) ? &q4g_h41i_hy4_mla_indexed_wmma_entry<3>
                                                        : &q4g_h41i_hy4_mla_indexed_wmma_entry<0>);
            Q4_LAUNCH(k, dim3(static_cast<unsigned>(gx64), static_cast<unsigned>(a.T), 1u), dim3(256u), 0u, s, a);
            Q4G_CHECK(Q4G(GetLastError)());
            return true;
        }
    }
    // Zero-barrier 8-wave split-KV one-pass F16/Q8/F32 kernel for tiny head counts (H < 8).
    if (static_cast<uint64_t>(a.H) > 2147483647ull || static_cast<uint64_t>(a.T) > 65535ull) {
        return false;
    }
    Q4_LAUNCH(q4g_h41i_hy4_mla_splitkv_entry,
              dim3(static_cast<unsigned>(a.H), static_cast<unsigned>(a.T), 1u), dim3(256u), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream;
    (void) a;
    (void) allow_fast;
    (void) prompt_fast;
    return false;
#endif
}

// -----------------------------------------------------------------------------
// 3. Nano (nemochonk) HIP coherent CPU-MoE graph handshake + fused route+quant
// -----------------------------------------------------------------------------

bool coherent_moe_channel_init(CoherentMoeChannel & ch, int device_id,
                               int32_t max_T, int32_t E, int32_t top_k) {
    coherent_moe_channel_destroy(ch);
    if (max_T <= 0 || E <= 0 || top_k <= 0) return false;
#if !defined(Q4_GPU_HIP) || defined(Q4_GPU_EMU)
    (void) device_id;
    return false;
#else
    Q4G_CHECK(Q4G(SetDevice)(device_id));

    auto alloc_coherent = [&](void ** hptr, void ** dptr, size_t bytes) -> bool {
        *hptr = nullptr;
        *dptr = nullptr;
        const hipError_t e = hipHostMalloc(hptr, bytes, hipHostMallocCoherent | hipHostMallocMapped);
        if (e != hipSuccess || *hptr == nullptr) {
            (void) hipGetLastError();
            return false;
        }
        if (hipHostGetDevicePointer(dptr, *hptr, 0) != hipSuccess || *dptr == nullptr) {
            (void) hipGetLastError();
            (void) hipHostFree(*hptr);
            *hptr = nullptr;
            return false;
        }
        std::memset(*hptr, 0, bytes);
        return true;
    };

    ch.device_id = device_id;
    ch.max_T     = max_T;
    ch.E         = E;
    ch.top_k     = top_k;
    void *hc = nullptr, *dc = nullptr;
    void *hx = nullptr, *dx = nullptr;
    void *hs = nullptr, *ds = nullptr;
    void *hw = nullptr, *dw = nullptr;
    void *ho = nullptr, *do_ = nullptr;
    const size_t x_bytes   = (size_t) max_T * (size_t) E * sizeof(float);
    const size_t sel_bytes = (size_t) max_T * (size_t) top_k * sizeof(int32_t);
    const size_t wt_bytes  = (size_t) max_T * (size_t) top_k * sizeof(float);

    if (!alloc_coherent(&hc, &dc, sizeof(CoherentHandshakeCtrl)) ||
        !alloc_coherent(&hx, &dx, x_bytes) ||
        !alloc_coherent(&hs, &ds, sel_bytes) ||
        !alloc_coherent(&hw, &dw, wt_bytes) ||
        !alloc_coherent(&ho, &do_, x_bytes)) {
        ch.h_ctrl    = static_cast<CoherentHandshakeCtrl *>(hc);
        ch.h_x       = static_cast<float *>(hx);
        ch.h_sel     = static_cast<int32_t *>(hs);
        ch.h_wts     = static_cast<float *>(hw);
        ch.h_cpu_out = static_cast<float *>(ho);
        coherent_moe_channel_destroy(ch);
        return false;
    }

    ch.h_ctrl    = static_cast<CoherentHandshakeCtrl *>(hc);
    ch.d_ctrl    = static_cast<CoherentHandshakeCtrl *>(dc);
    ch.h_x       = static_cast<float *>(hx);
    ch.d_x       = static_cast<float *>(dx);
    ch.h_sel     = static_cast<int32_t *>(hs);
    ch.d_sel     = static_cast<int32_t *>(ds);
    ch.h_wts     = static_cast<float *>(hw);
    ch.d_wts     = static_cast<float *>(dw);
    ch.h_cpu_out = static_cast<float *>(ho);
    ch.d_cpu_out = static_cast<float *>(do_);
    ch.coherent  = true;
    return true;
#endif
}

void coherent_moe_channel_destroy(CoherentMoeChannel & ch) noexcept {
    auto free_one = [](void * p) noexcept {
        if (p == nullptr) return;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        (void) hipHostFree(p);
#else
        (void) q4g_free_host(p);
#endif
    };
    free_one(ch.h_ctrl);
    free_one(ch.h_x);
    free_one(ch.h_sel);
    free_one(ch.h_wts);
    free_one(ch.h_cpu_out);
    ch = CoherentMoeChannel{};
}

void nc_coherent_moe_handshake_launch(void * stream, const CoherentMoeChannel & ch,
                                      const float * d_x_in, const int32_t * d_sel_in,
                                      const float * d_wts_in, float * d_out_accum,
                                      int32_t T, uint32_t max_spins) {
    if (!ch.coherent || ch.d_ctrl == nullptr || T <= 0 || T > ch.max_T) {
        throw std::invalid_argument("nc_coherent_moe_handshake_launch: invalid channel or T");
    }
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4a_nc_coherent_handshake a{};
    a.ctrl         = ch.d_ctrl;
    a.d_x_in       = d_x_in;
    a.d_sel_in     = d_sel_in;
    a.d_wts_in     = d_wts_in;
    a.d_x_shared   = ch.d_x;
    a.d_sel_shared = ch.d_sel;
    a.d_wts_shared = ch.d_wts;
    a.d_cpu_out    = ch.d_cpu_out;
    a.d_out_accum  = d_out_accum;
    a.T            = T;
    a.E            = ch.E;
    a.top_k        = ch.top_k;
    a.max_spins    = max_spins;
    Q4_LAUNCH((&q4g_h41i_nc_coherent_handshake_entry<256>), dim3(1u, 1u, 1u), dim3(256u), 0u,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
#else
    (void) stream; (void) d_x_in; (void) d_sel_in; (void) d_wts_in; (void) d_out_accum; (void) max_spins;
#endif
}

bool coherent_moe_host_wait_gpu(const CoherentMoeChannel & ch, uint32_t target_seq,
                                uint64_t timeout_us) {
    if (!ch.coherent || ch.h_ctrl == nullptr) return false;
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        uint32_t seq = 0u;
#if defined(_MSC_VER) && !defined(__clang__)
        seq = *reinterpret_cast<const volatile uint32_t *>(&ch.h_ctrl->gpu_seq);
        std::atomic_thread_fence(std::memory_order_acquire);
#else
        seq = __atomic_load_n(&ch.h_ctrl->gpu_seq, __ATOMIC_ACQUIRE);
#endif
        if (seq >= target_seq) return true;
        const uint64_t elapsed =
            (uint64_t) std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= timeout_us) return false;
        std::this_thread::yield();
    }
}

void coherent_moe_host_signal_done(CoherentMoeChannel & ch, uint32_t seq, uint32_t status) {
    if (!ch.coherent || ch.h_ctrl == nullptr) return;
#if defined(_MSC_VER) && !defined(__clang__)
    std::atomic_thread_fence(std::memory_order_release);
    *reinterpret_cast<volatile uint32_t *>(&ch.h_ctrl->status)  = status;
    *reinterpret_cast<volatile uint32_t *>(&ch.h_ctrl->cpu_seq) = seq;
#else
    __atomic_store_n(&ch.h_ctrl->status, status, __ATOMIC_RELEASE);
    __atomic_store_n(&ch.h_ctrl->cpu_seq, seq, __ATOMIC_RELEASE);
#endif
}

void nc_fused_route_quant(int device_id, void * stream,
                          const float * d_logits, const float * d_bias,
                          const float * d_x_act,
                          int32_t * d_sel_idx, float * d_sel_wt,
                          int32_t * d_q_out, float * d_d_out, float * d_s_out,
                          int32_t T, int32_t n_expert, int32_t top_k,
                          int32_t n_in, int32_t bias_mode, float routed_scale) {
    if (T <= 0 || n_expert <= 0 || top_k <= 0 || top_k > 256) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4a_nc_route_quant a{};
    a.logits       = d_logits;
    a.bias         = d_bias;
    a.x_act        = d_x_act;
    a.sel_idx      = d_sel_idx;
    a.sel_wt       = d_sel_wt;
    a.q_out        = d_q_out;
    a.d_out        = d_d_out;
    a.s_out        = d_s_out;
    a.T            = T;
    a.n_expert     = n_expert;
    a.top_k        = top_k;
    a.n_in         = n_in;
    a.bias_mode    = bias_mode;
    a.routed_scale = routed_scale;
    Q4_LAUNCH((&q4g_h41i_nc_route_quant_entry<256>), dim3((unsigned) T, 1u, 1u), dim3(256u), 0u, s, a);
    Q4G_CHECK(Q4G(GetLastError)());
#else
    q4a_nc ra{};
    ra.op           = q4_nc_moe_route;
    ra.T            = T;
    ra.n_expert     = n_expert;
    ra.top_k        = top_k;
    ra.mode         = bias_mode;
    ra.routed_scale = routed_scale;
    ra.x            = d_logits;
    ra.x2           = d_bias;
    ra.sel_idx      = d_sel_idx;
    ra.scores       = d_sel_wt;
    q4g_nc_ext(s, ra);
    if (d_x_act != nullptr && d_q_out != nullptr && d_d_out != nullptr && n_in > 0 && (n_in & 31) == 0) {
        Q4_LAUNCH((&q4g_h41i_nc_quant_p1_fallback_entry<256>), dim3((unsigned) T, 1u, 1u), dim3(256u), 0u, s,
                  d_x_act, d_q_out, d_d_out, d_s_out, T, n_in);
        Q4G_CHECK(Q4G(GetLastError)());
    }
#endif
}

bool try_nc_gdp_step_rdna(void * stream, const q4a_nc & a, bool allow_fast) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!allow_fast || a.T < 1 || a.H <= 0 || a.D != 128 || a.VD <= 0 || a.HH <= 0 || a.HH > 8 ||
        a.state == nullptr || (((uintptr_t) a.state) & 15u) != 0u || !current_device_is_rdna_wmma()) {
        return false;
    }
    const unsigned split_v = (unsigned) ((a.VD + 15) / 16);
    Q4_LAUNCH((&q4g_h41i_nc_gdp_step_rdna_entry<256>), dim3((unsigned) a.H, split_v, 1u), dim3(256u), 0u,
              reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream;
    (void) a;
    (void) allow_fast;
    return false;
#endif
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
namespace {

__device__ __forceinline__ float ik2_z_fast_expf(float x) {
    return exp2f(x * 1.4426950408889634f);
}
__device__ __forceinline__ float ik2_z_fast_sigmoid(float x) {
    return 1.0f / (1.0f + ik2_z_fast_expf(-x));
}
__device__ __forceinline__ float ik2_z_fast_tanhf(float x) {
    if (x >= 0.0f) {
        const float e = ik2_z_fast_expf(-2.0f * x);
        return (1.0f - e) / (1.0f + e);
    }
    const float e = ik2_z_fast_expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}
__device__ __forceinline__ void ik2_z_ld4f(const float * p, float & a, float & b, float & c, float & d) {
    if ((((uintptr_t) p) & 15u) == 0u) {
        const float4 v = *reinterpret_cast<const float4 *>(p);
        a = v.x; b = v.y; c = v.z; d = v.w;
    } else {
        a = p[0]; b = p[1]; c = p[2]; d = p[3];
    }
}
__device__ __forceinline__ void ik2_z_st4f(float * p, float a, float b, float c, float d) {
    if ((((uintptr_t) p) & 15u) == 0u) {
        *reinterpret_cast<float4 *>(p) = make_float4(a, b, c, d);
    } else {
        p[0] = a; p[1] = b; p[2] = c; p[3] = d;
    }
}
__device__ __forceinline__ float ik2_z_sum16(float v) {
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}
__device__ __forceinline__ float ik2_z_sum32(float v) {
    v = ik2_z_sum16(v);
    v += __shfl_xor(v, 16);
    return v;
}

__global__ void __launch_bounds__(256)
q4g_h41i_ik2_attn_res_dual_entry(const maya::rdna_h41i::Ik2AttnResDualDesc d) {
    __shared__ float sm[160];
    const int t   = (int) blockIdx.x;
    const int qg  = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (t >= d.T || qg >= 4 + d.nq_attn) return;

    const bool is_msg = (qg < 4);
    const int  qi     = is_msg ? qg : (qg - 4);
    const int  E      = d.E;
    const int  ns     = is_msg ? d.n_bank_states : d.n_blk_states;
    const float * const * states = is_msg ? d.bank_states : d.blk_states;
    const float * xrow = is_msg ? nullptr : (d.d_h + (size_t) t * (size_t) E);
    const float * qrow = is_msg
        ? ((qi >= 2) ? (d.msg_q2 + (size_t) (qi - 2) * (size_t) E) : (d.msg_q + (size_t) qi * (size_t) E))
        : (d.attn_q + (size_t) qi * (size_t) E);
    float * dst = (is_msg ? d.msg_outs[qi] : d.attn_outs[qi]) + (size_t) t * (size_t) E;

    const int w32 = tid >> 5;
    const int l32 = tid & 31;
    const int l16 = l32 & 15;
    const int g16 = tid >> 4;
    const float inv_sqrt_e = 1.0f / sqrtf((float) E);
    float * red    = sm;         // 17 * 8 = 136 floats
    float * sc_lds = sm + 136;   // 16 floats

    const int n_pre = (xrow != nullptr) ? (ns - 1) : ns;
    float part[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) part[k] = 0.0f;
    float sq_x = 0.0f;
    const int e4 = E >> 2;
    for (int i = tid; i < e4; i += 256) {
        const int e0 = i << 2;
        float q0, q1, q2, q3;
        ik2_z_ld4f(qrow + e0, q0, q1, q2, q3);
        for (int k = 0; k < n_pre; ++k) {
            float s0, s1, s2, s3;
            ik2_z_ld4f(states[k] + (size_t) t * (size_t) E + (size_t) e0, s0, s1, s2, s3);
            part[k] = fmaf(q0, s0, fmaf(q1, s1, fmaf(q2, s2, fmaf(q3, s3, part[k]))));
        }
        if (xrow != nullptr) {
            float x0, x1, x2, x3;
            ik2_z_ld4f(xrow + e0, x0, x1, x2, x3);
            part[n_pre] += fmaf(q0, x0, fmaf(q1, x1, fmaf(q2, x2, q3 * x3)));
            sq_x = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, sq_x))));
        }
    }
    for (int k = 0; k < ns; ++k) {
        const float s32 = ik2_z_sum32(part[k]);
        if (l32 == 0) red[k * 8 + w32] = s32;
    }
    if (xrow != nullptr) {
        const float s32 = ik2_z_sum32(sq_x);
        if (l32 == 0) red[16 * 8 + w32] = s32;
    }
    __syncthreads();
    if (w32 == 0) {
        float inv_rms = 1.0f;
        if (xrow != nullptr) {
            float gs = (l16 < 8) ? red[16 * 8 + l16] : 0.0f;
            inv_rms = 1.0f / sqrtf(ik2_z_sum16(gs) / (float) E + d.rms_eps);
        }
        float sc_k = -INFINITY;
        if (l16 < ns) {
            float s = 0.0f;
            #pragma unroll
            for (int g = 0; g < 8; ++g) s += red[l16 * 8 + g];
            if (xrow != nullptr && l16 == ns - 1) s *= inv_rms;
            sc_k = s * inv_sqrt_e;
        }
        float mx = sc_k;
        mx = fmaxf(mx, __shfl_xor(mx, 8));
        mx = fmaxf(mx, __shfl_xor(mx, 4));
        mx = fmaxf(mx, __shfl_xor(mx, 2));
        mx = fmaxf(mx, __shfl_xor(mx, 1));
        const float ek    = (l16 < ns) ? ik2_z_fast_expf(sc_k - mx) : 0.0f;
        const float denom = ik2_z_sum16(ek);
        const float inv_d = denom > 0.0f ? (1.0f / denom) : 0.0f;
        if (g16 == 0 && l16 < ns) {
            float w = ek * inv_d;
            if (xrow != nullptr && l16 == ns - 1) w *= inv_rms;
            sc_lds[l16] = w;
        }
    }
    __syncthreads();
    for (int i = tid; i < e4; i += 256) {
        const int e0 = i << 2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int k = 0; k < n_pre; ++k) {
            const float wk = sc_lds[k];
            float s0, s1, s2, s3;
            ik2_z_ld4f(states[k] + (size_t) t * (size_t) E + (size_t) e0, s0, s1, s2, s3);
            a0 = fmaf(wk, s0, a0); a1 = fmaf(wk, s1, a1);
            a2 = fmaf(wk, s2, a2); a3 = fmaf(wk, s3, a3);
        }
        if (xrow != nullptr) {
            const float wk = sc_lds[n_pre];
            float x0, x1, x2, x3;
            ik2_z_ld4f(xrow + e0, x0, x1, x2, x3);
            a0 = fmaf(wk, x0, a0); a1 = fmaf(wk, x1, a1);
            a2 = fmaf(wk, x2, a2); a3 = fmaf(wk, x3, a3);
        }
        ik2_z_st4f(dst + e0, a0, a1, a2, a3);
    }
}

// Grid: ((n_expert + 1) / 2, T, 1), blockDim: 64 (2 waves = 2 expert rows per WG -> 64 WGs for NE=128).
// Last arriving WG for token t runs sigmoid top-k selection with separate validity/picked tracking.
__global__ void __launch_bounds__(64)
q4g_h41i_ik2_f32_router_fused_entry(const maya::rdna_h41i::Ik2F32RouterDesc d, uint32_t n_wgs_x) {
    const int bx  = (int) blockIdx.x;
    const int t   = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int w32 = tid >> 5;
    const int l32 = tid & 31;
    if (t >= d.T) return;

    const int ex = bx * 2 + w32;
    const int e4 = d.E >> 2;
    const float * xrow = d.d_fn + (size_t) t * (size_t) d.E;
    float *       rl   = d.d_rlog + (size_t) t * (size_t) d.n_expert;

    if (ex < d.n_expert) {
        const float * wr = d.w_router + (size_t) ex * (size_t) d.E;
        float acc = 0.0f;
        for (int i = l32; i < e4; i += 32) {
            const int e0 = i << 2;
            float x0, x1, x2, x3, w0, w1, w2, w3;
            ik2_z_ld4f(xrow + e0, x0, x1, x2, x3);
            ik2_z_ld4f(wr + e0, w0, w1, w2, w3);
            acc = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, fmaf(w3, x3, acc))));
        }
        const float v = ik2_z_sum32(acc);
        if (l32 == 0) rl[ex] = v;
    }
    __syncthreads();

    __shared__ uint32_t s_last;
    if (tid == 0) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        const uint32_t arr =
            __hip_atomic_fetch_add(&d.d_done[t], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        s_last = (arr == n_wgs_x) ? 1u : 0u;
        if (s_last != 0u) {
            __hip_atomic_store(&d.d_done[t], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (s_last == 0u || w32 != 0) return;

    const int ne     = d.n_expert;
    const int k_used = d.k_used;
    float    s[4], b[4];
    int32_t  avail[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = l32 + i * 32;
        if (e < ne) {
            const float raw    = rl[e];
            const bool  raw_ok = q4_isfinite_f32(raw);
            const float bias_e = (d.router_bias != nullptr) ? d.router_bias[e] : 0.0f;
            const bool  b_ok   = q4_isfinite_f32(bias_e);
            const float sv     = raw_ok ? ik2_z_fast_sigmoid(raw) : 0.0f;
            const float bv     = (raw_ok && b_ok) ? (sv + bias_e) : -INFINITY;
            const bool  ok     = raw_ok && b_ok && q4_isfinite_f32(sv) && q4_isfinite_f32(bv);
            avail[i] = ok ? 1 : 0;
            s[i]     = ok ? sv : 0.0f;
            b[i]     = ok ? bv : -INFINITY;
        } else {
            avail[i] = 0;
            s[i]     = 0.0f;
            b[i]     = -INFINITY;
        }
    }
    int32_t * sel = d.d_sel + (size_t) t * (size_t) k_used;
    float *   wts = d.d_wts + (size_t) t * (size_t) k_used;
    float     sum = 0.0f;
    for (int j = 0; j < k_used; ++j) {
        int32_t ma = avail[0];
        float   mv = b[0];
        float   ms = s[0];
        int32_t mi = ma != 0 ? l32 : INT32_MAX;
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            const int32_t ca = avail[i];
            const int32_t ei = ca != 0 ? (l32 + i * 32) : INT32_MAX;
            if ((ca > ma) || (ca == 1 && ma == 1 && (b[i] > mv || (b[i] == mv && ei < mi)))) {
                ma = ca; mv = b[i]; ms = s[i]; mi = ei;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int32_t oa = __shfl_xor(ma, off);
            const float   ov = __shfl_xor(mv, off);
            const float   os = __shfl_xor(ms, off);
            const int32_t oi = __shfl_xor(mi, off);
            if ((oa > ma) || (oa == 1 && ma == 1 && (ov > mv || (ov == mv && oi < mi)))) {
                ma = oa; mv = ov; ms = os; mi = oi;
            }
        }
        if (ma != 0 && (mi & 31) == l32) {
            const int slot = mi >> 5;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (slot == i) {
                    avail[i] = 0;
                    b[i]     = -INFINITY;
                    s[i]     = 0.0f;
                }
            }
        }
        if (l32 == 0) {
            if (ma != 0) {
                sel[j] = mi;
                wts[j] = ms;
                sum += ms;
            } else {
                sel[j] = -1;
                wts[j] = 0.0f;
            }
        }
    }
    if (l32 == 0) {
        const float inv = (sum > 0.0f) ? (d.route_scale / (sum + 1e-20f)) : 0.0f;
        for (int j = 0; j < k_used; ++j) {
            wts[j] = (sel[j] >= 0) ? (wts[j] * inv) : 0.0f;
        }
    }
}

// Grid: (n_wgs_x, T, nq), blockDim: 256 (16 groups x 16 lanes -> 16 elems/pass, 4 passes = 64 elems/WG -> 36 WGs for E=2304).
// Stages the 64 blended outputs in LDS and reduces using the exact 4-value quad grouping and 16-lane butterfly
// of q4k_w34.h::q4k_ik2_multi_norm (passing E=1024, y[0]=4096, y[2,4,6,8,10,12,14]=1 -> 2^24 + 6 bit-exact).
__global__ void __launch_bounds__(256)
q4g_h41i_ik2_loop_blend_norm_entry(const maya::rdna_h41i::Ik2LoopBlendNormDesc d, uint32_t n_wgs_x) {
    __shared__ float sm[208];  // sm[0..127] = g_src, sm[128..191] = 64 WG outputs, sm[192] = inv_rms
    const int bx  = (int) blockIdx.x;
    const int t   = (int) blockIdx.y;
    const int qi  = (int) blockIdx.z;
    const int tid = (int) threadIdx.x;
    if (t >= d.T || qi >= d.nq) return;

    const int E   = d.E;
    const int R   = d.R;
    const int r4  = R >> 2;
    const int g16 = tid >> 4;
    const int l16 = tid & 15;

    const float * g_src = d.g_all[qi] + (size_t) t * (size_t) R;
    if (tid < R) sm[tid] = g_src[tid];
    if (tid < 64) sm[128 + tid] = 0.0f;
    __syncthreads();

    const float * wf   = d.w_f[qi];
    const float * wg   = d.w_g[qi];
    const float * xr   = d.x_src[qi] + (size_t) t * (size_t) E;
    const float * mr   = d.m_src[qi] + (size_t) t * (size_t) E;
    float *       odst = d.out[qi] + (size_t) t * (size_t) E;

    const int e_start = bx * 64;
    const int e_end   = (e_start + 64 < E) ? (e_start + 64) : E;
    for (int e = e_start + g16; e < e_end; e += 16) {
        const float * wfe = wf + (size_t) e * (size_t) R;
        const float * wge = wg + (size_t) e * (size_t) R;
        float fa = 0.0f, ga = 0.0f;
        for (int i = l16; i < r4; i += 16) {
            const int r0 = i << 2;
            float f0, f1, f2, f3, g0, g1, g2, g3;
            ik2_z_ld4f(wfe + r0, f0, f1, f2, f3);
            ik2_z_ld4f(wge + r0, g0, g1, g2, g3);
            const float v0 = sm[r0 + 0], v1 = sm[r0 + 1], v2 = sm[r0 + 2], v3 = sm[r0 + 3];
            fa = fmaf(f0, v0, fmaf(f1, v1, fmaf(f2, v2, fmaf(f3, v3, fa))));
            ga = fmaf(g0, v0, fmaf(g1, v1, fmaf(g2, v2, fmaf(g3, v3, ga))));
        }
        const float fp = ik2_z_sum16(fa);
        const float gp = ik2_z_sum16(ga);
        if (l16 == 0) {
            const float fg = ik2_z_fast_tanhf(fp);
            const float gn = ik2_z_fast_tanhf(gp);
            const float ov = (1.0f - fg) * xr[e] + gn * mr[e];
            odst[e] = ov;
            sm[128 + (e - e_start)] = ov;
        }
    }
    __syncthreads();

    const int slot = t * d.nq + qi;
    __shared__ uint32_t s_last;
    // For E <= 1024, each WG holds one exact 16-lane group of q4k_w34.h:5305-5313.
    // For E > 1024, the last arriving WG runs the exact 256-thread stride-1024 accumulation over odst.
    if (tid < 16) {
        float tot_wg = 0.0f;
        if (E <= 1024) {
            const int   q0  = 128 + (tid << 2);
            const float v0  = sm[q0 + 0];
            const float v1  = sm[q0 + 1];
            const float v2  = sm[q0 + 2];
            const float v3  = sm[q0 + 3];
            const float sq4 = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, 0.0f))));
            tot_wg = ik2_z_sum16(sq4);
        }
        if (tid == 0) {
            if (E <= 1024) {
                d.d_sq_buf[(size_t) slot * 64u + (size_t) bx] = tot_wg;
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            const uint32_t arr =
                __hip_atomic_fetch_add(&d.d_done[slot], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
            s_last = (arr == n_wgs_x) ? 1u : 0u;
            if (s_last != 0u) {
                __hip_atomic_store(&d.d_done[slot], 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    __syncthreads();
    if (s_last == 0u) return;

    const int e4 = E >> 2;
    if (E > 1024) {
        // Exact 256-thread stride-1024 quad FMA + 16-group butterfly matching q4k_w34.h:5305-5313 bit-for-bit.
        float sq = 0.0f;
        for (int i = tid; i < e4; i += 256) {
            const int e0 = i << 2;
            float a0, a1, a2, a3;
            ik2_z_ld4f(odst + e0, a0, a1, a2, a3);
            sq = fmaf(a0, a0, fmaf(a1, a1, fmaf(a2, a2, fmaf(a3, a3, sq))));
        }
        const float gsum = ik2_z_sum16(sq);
        if (l16 == 0) {
            sm[128 + g16] = gsum;
        }
        __syncthreads();
        if (tid < 16) {
            const float sq_all = ik2_z_sum16(sm[128 + tid]);
            if (tid == 0) {
                sm[192] = 1.0f / sqrtf(sq_all / (float) E + d.rms_eps);
            }
        }
    } else if (tid < 16) {
        const float * sqp = d.d_sq_buf + (size_t) slot * 64u;
        const float   acc = ((uint32_t) tid < n_wgs_x) ? sqp[tid] : 0.0f;
        const float   sq_all = ik2_z_sum16(acc);
        if (tid == 0) {
            sm[192] = 1.0f / sqrtf(sq_all / (float) E + d.rms_eps);
        }
    }
    __syncthreads();
    const float inv = sm[192];
    const float * nw = d.norm_w[qi];
    for (int i = tid; i < e4; i += 256) {
        const int e0 = i << 2;
        float a0, a1, a2, a3, nw0, nw1, nw2, nw3;
        ik2_z_ld4f(odst + e0, a0, a1, a2, a3);
        ik2_z_ld4f(nw + e0, nw0, nw1, nw2, nw3);
        ik2_z_st4f(odst + e0, a0 * inv * nw0, a1 * inv * nw1, a2 * inv * nw2, a3 * inv * nw3);
    }
}

inline bool ik2_spans_overlap(const void * a, uint64_t a_bytes, const void * b, uint64_t b_bytes) noexcept {
    return spans_overlap_or_wrap(a, a_bytes, b, b_bytes);
}

}  // namespace

void q4g_h41i_check_ik2() {
    q4g_check_kernel(&q4g_h41i_ik2_attn_res_dual_entry, 256, "q4g_h41i_ik2_attn_res_dual<256>");
    q4g_check_kernel(&q4g_h41i_ik2_f32_router_fused_entry, 64, "q4g_h41i_ik2_f32_router_fused<64>");
    q4g_check_kernel(&q4g_h41i_ik2_loop_blend_norm_entry, 256, "q4g_h41i_ik2_loop_blend_norm<256>");
}
#endif

bool try_ik2_attn_res_dual_rdna(void * stream, const Ik2AttnResDualDesc & d, bool fast_mode) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!fast_mode || d.T <= 0 || d.T > 8 || d.E <= 0 || (d.E & 3) != 0 || (d.nq_attn != 1 && d.nq_attn != 3) ||
        d.n_bank_states <= 0 || d.n_bank_states > 16 || d.n_blk_states <= 0 || d.n_blk_states > 16 ||
        d.msg_q == nullptr || d.msg_q2 == nullptr || d.attn_q == nullptr || d.d_h == nullptr ||
        !ptr_aligned(d.msg_q, alignof(float)) || !ptr_aligned(d.msg_q2, alignof(float)) ||
        !ptr_aligned(d.attn_q, alignof(float)) || !ptr_aligned(d.d_h, alignof(float)) ||
        !current_device_is_rdna_wmma()) {
        return false;
    }
    uint64_t te_el = 0ull, te_b = 0ull, q2_b = 0ull, qa_el = 0ull, qa_b = 0ull;
    if (!checked_mul_u64(static_cast<uint64_t>(d.T), static_cast<uint64_t>(d.E), te_el) ||
        !checked_mul_u64(te_el, sizeof(float), te_b) ||
        !checked_mul_u64(2ull * sizeof(float), static_cast<uint64_t>(d.E), q2_b) ||
        !checked_mul_u64(static_cast<uint64_t>(d.nq_attn), static_cast<uint64_t>(d.E), qa_el) ||
        !checked_mul_u64(qa_el, sizeof(float), qa_b)) {
        return false;
    }
    for (int i = 0; i < d.n_bank_states; ++i) {
        if (d.bank_states[i] == nullptr || !ptr_aligned(d.bank_states[i], alignof(float))) return false;
    }
    for (int i = 0; i < d.n_blk_states - 1; ++i) {
        if (d.blk_states[i] == nullptr || !ptr_aligned(d.blk_states[i], alignof(float))) return false;
    }
    const int n_out_tot = 4 + d.nq_attn;
    float * outs[7] = {};
    for (int j = 0; j < 4; ++j) {
        if (d.msg_outs[j] == nullptr || !ptr_aligned(d.msg_outs[j], alignof(float))) return false;
        outs[j] = d.msg_outs[j];
    }
    for (int j = 0; j < d.nq_attn; ++j) {
        if (d.attn_outs[j] == nullptr || !ptr_aligned(d.attn_outs[j], alignof(float))) return false;
        outs[4 + j] = d.attn_outs[j];
    }
    for (int i = 0; i < n_out_tot; ++i) {
        for (int j = i + 1; j < n_out_tot; ++j) {
            if (ik2_spans_overlap(outs[i], te_b, outs[j], te_b)) return false;
        }
        if (ik2_spans_overlap(outs[i], te_b, d.d_h, te_b) ||
            ik2_spans_overlap(outs[i], te_b, d.msg_q, q2_b) ||
            ik2_spans_overlap(outs[i], te_b, d.msg_q2, q2_b) ||
            ik2_spans_overlap(outs[i], te_b, d.attn_q, qa_b)) {
            return false;
        }
        for (int k = 0; k < d.n_bank_states; ++k) {
            if (ik2_spans_overlap(outs[i], te_b, d.bank_states[k], te_b)) return false;
        }
        for (int k = 0; k < d.n_blk_states - 1; ++k) {
            if (ik2_spans_overlap(outs[i], te_b, d.blk_states[k], te_b)) return false;
        }
    }
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
    Q4_LAUNCH((&q4g_h41i_ik2_attn_res_dual_entry), dim3((unsigned) d.T, (unsigned) (4 + d.nq_attn), 1u), dim3(256u),
              0u, s, d);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream; (void) d; (void) fast_mode;
    return false;
#endif
}

bool try_ik2_f32_router_fused_rdna(void * stream, const Ik2F32RouterDesc & d, bool fast_mode) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!fast_mode || d.T <= 0 || d.T > 8 || d.E <= 0 || (d.E & 3) != 0 || d.n_expert <= 0 || d.n_expert > 128 ||
        d.k_used <= 0 || d.k_used > 16 || d.k_used > d.n_expert || d.d_fn == nullptr || d.w_router == nullptr ||
        d.d_rlog == nullptr || d.d_sel == nullptr || d.d_wts == nullptr || d.d_done == nullptr ||
        !ptr_aligned(d.d_fn, alignof(float)) || !ptr_aligned(d.w_router, alignof(float)) ||
        (d.router_bias != nullptr && !ptr_aligned(d.router_bias, alignof(float))) ||
        !ptr_aligned(d.d_rlog, alignof(float)) || !ptr_aligned(d.d_sel, alignof(int32_t)) ||
        !ptr_aligned(d.d_wts, alignof(float)) || !ptr_aligned(d.d_done, alignof(uint32_t)) ||
        !current_device_is_rdna_wmma()) {
        return false;
    }
    uint64_t row_b = 0ull, fn_b = 0ull, wr_b = 0ull, rlog_b = 0ull, sel_b = 0ull, wts_b = 0ull;
    if (!checked_mul_u64(static_cast<uint64_t>(d.E), sizeof(float), row_b) ||
        d.w_router_row_bytes != row_b ||
        !checked_mul_u64(static_cast<uint64_t>(d.T), row_b, fn_b) ||
        !checked_mul_u64(static_cast<uint64_t>(d.n_expert), row_b, wr_b) ||
        !checked_mul_u64(static_cast<uint64_t>(d.T) * static_cast<uint64_t>(d.n_expert), sizeof(float), rlog_b) ||
        !checked_mul_u64(static_cast<uint64_t>(d.T) * static_cast<uint64_t>(d.k_used), sizeof(int32_t), sel_b) ||
        !checked_mul_u64(static_cast<uint64_t>(d.T) * static_cast<uint64_t>(d.k_used), sizeof(float), wts_b)) {
        return false;
    }
    const uint64_t bias_b = (d.router_bias != nullptr)
                                ? (static_cast<uint64_t>(d.n_expert) * sizeof(float))
                                : 0ull;
    const uint64_t done_b = static_cast<uint64_t>(d.T) * sizeof(uint32_t);
    const void * wr_ptrs[4] = {d.d_rlog, d.d_sel, d.d_wts, d.d_done};
    const uint64_t wr_sz[4] = {rlog_b, sel_b, wts_b, done_b};
    const void * rd_ptrs[3] = {d.d_fn, d.w_router, d.router_bias};
    const uint64_t rd_sz[3] = {fn_b, wr_b, bias_b};
    for (int i = 0; i < 4; ++i) {
        for (int j = i + 1; j < 4; ++j) {
            if (ik2_spans_overlap(wr_ptrs[i], wr_sz[i], wr_ptrs[j], wr_sz[j])) return false;
        }
        for (int j = 0; j < 3; ++j) {
            if (ik2_spans_overlap(wr_ptrs[i], wr_sz[i], rd_ptrs[j], rd_sz[j])) return false;
        }
    }
    const uint32_t n_wgs_x = (uint32_t) ((static_cast<uint64_t>(d.n_expert) + 1ull) / 2ull);
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
    Q4_LAUNCH((&q4g_h41i_ik2_f32_router_fused_entry), dim3(n_wgs_x, (unsigned) d.T, 1u), dim3(64u), 0u, s, d, n_wgs_x);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream; (void) d; (void) fast_mode;
    return false;
#endif
}

bool try_ik2_loop_blend_norm_rdna(void * stream, const Ik2LoopBlendNormDesc & d, bool fast_mode) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!fast_mode || d.T <= 0 || d.T > 8 || d.E <= 0 || (d.E & 3) != 0 || d.E > 4096 || d.R <= 0 || d.R > 128 ||
        (d.R & 3) != 0 || (d.nq != 1 && d.nq != 3) || d.d_sq_buf == nullptr || d.d_done == nullptr ||
        !ptr_aligned(d.d_sq_buf, alignof(float)) || !ptr_aligned(d.d_done, alignof(uint32_t)) ||
        !current_device_is_rdna_wmma()) {
        return false;
    }
    uint64_t te_b = 0ull, tr_b = 0ull, er_b = 0ull, e_b = 0ull;
    if (!checked_mul_u64(static_cast<uint64_t>(d.T) * static_cast<uint64_t>(d.E), sizeof(float), te_b) ||
        !checked_mul_u64(static_cast<uint64_t>(d.T) * static_cast<uint64_t>(d.R), sizeof(float), tr_b) ||
        !checked_mul_u64(static_cast<uint64_t>(d.E) * static_cast<uint64_t>(d.R), sizeof(float), er_b) ||
        !checked_mul_u64(static_cast<uint64_t>(d.E), sizeof(float), e_b)) {
        return false;
    }
    const uint64_t sq_b   = static_cast<uint64_t>(d.T) * static_cast<uint64_t>(d.nq) * 64ull * sizeof(float);
    const uint64_t done_b = static_cast<uint64_t>(d.T) * static_cast<uint64_t>(d.nq) * sizeof(uint32_t);
    if (ik2_spans_overlap(d.d_sq_buf, sq_b, d.d_done, done_b)) return false;
    for (int i = 0; i < d.nq; ++i) {
        if (d.g_all[i] == nullptr || d.w_f[i] == nullptr || d.w_g[i] == nullptr || d.x_src[i] == nullptr ||
            d.m_src[i] == nullptr || d.norm_w[i] == nullptr || d.out[i] == nullptr ||
            !ptr_aligned(d.g_all[i], alignof(float)) || !ptr_aligned(d.w_f[i], alignof(float)) ||
            !ptr_aligned(d.w_g[i], alignof(float)) || !ptr_aligned(d.x_src[i], alignof(float)) ||
            !ptr_aligned(d.m_src[i], alignof(float)) || !ptr_aligned(d.norm_w[i], alignof(float)) ||
            !ptr_aligned(d.out[i], alignof(float))) {
            return false;
        }
        if (ik2_spans_overlap(d.out[i], te_b, d.d_sq_buf, sq_b) ||
            ik2_spans_overlap(d.out[i], te_b, d.d_done, done_b)) {
            return false;
        }
        for (int j = 0; j < d.nq; ++j) {
            if (i != j && ik2_spans_overlap(d.out[i], te_b, d.out[j], te_b)) return false;
            const void * ins[6] = {d.g_all[j], d.w_f[j], d.w_g[j], d.x_src[j], d.m_src[j], d.norm_w[j]};
            const uint64_t isz[6] = {tr_b, er_b, er_b, te_b, te_b, e_b};
            for (int k = 0; k < 6; ++k) {
                if (ik2_spans_overlap(d.out[i], te_b, ins[k], isz[k]) ||
                    ik2_spans_overlap(d.d_sq_buf, sq_b, ins[k], isz[k]) ||
                    ik2_spans_overlap(d.d_done, done_b, ins[k], isz[k])) {
                    return false;
                }
            }
        }
    }
    const uint32_t n_wgs_x = (uint32_t) ((static_cast<uint64_t>(d.E) + 63ull) / 64ull);
    if (n_wgs_x == 0u || n_wgs_x > 64u) return false;
    q4g_stream_t s = reinterpret_cast<q4g_stream_t>(stream);
    Q4_LAUNCH((&q4g_h41i_ik2_loop_blend_norm_entry), dim3(n_wgs_x, (unsigned) d.T, (unsigned) d.nq), dim3(256u), 0u, s,
              d, n_wgs_x);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream; (void) d; (void) fast_mode;
    return false;
#endif
}

bool try_nc_moe_w1_rdna(void * stream, const q4a_nc & a) {
    // Generic q4k_nc_moe_w1_sqrelu_fast_body already runs 32 rows/block P=1 Q8_1 on HIP.
    (void) stream;
    (void) a;
    return false;
}

bool try_nc_moe_w2_rdna(void * stream, const q4a_nc & a) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (a.mode != 1 || a.T < 1 || a.T > 8 || (a.w_d.n_in & 31) != 0 || a.w_d.n_in <= 0 || a.w_d.n_in > 8192 ||
        a.w_d.row_bytes == 0u || !current_device_is_rdna_wmma()) {
        return false;
    }
    void (*kf)(const q4a_nc) = nullptr;
    bool need_s = false;
    switch (a.w_d.type) {
        case q4::T_IQ2_S:
            kf = &q4g_h41i_nc_moe_w2_rdna_entry<256, q4::T_IQ2_S>;
            need_s = q4fq<q4::T_IQ2_S>::OFF;
            break;
        case q4::T_IQ3_XXS:
            kf = &q4g_h41i_nc_moe_w2_rdna_entry<256, q4::T_IQ3_XXS>;
            need_s = q4fq<q4::T_IQ3_XXS>::OFF;
            break;
        case q4::T_IQ3_S:
            kf = &q4g_h41i_nc_moe_w2_rdna_entry<256, q4::T_IQ3_S>;
            need_s = q4fq<q4::T_IQ3_S>::OFF;
            break;
        default:
            break;
    }
    if (kf == nullptr) return false;
    const size_t nb   = (size_t) (a.w_d.n_in >> 5);
    const size_t qlds = ((nb * 8u * sizeof(int) + 15u) & ~(size_t) 15u) +
                        ((nb * sizeof(float) + 15u) & ~(size_t) 15u) +
                        (need_s ? ((nb * sizeof(float) + 15u) & ~(size_t) 15u) : 0u);
    if (qlds > (size_t) Q4_LDS_MAX) return false;
    const unsigned gx = (unsigned) ((a.w_d.n_out + 7) / 8);
    Q4_LAUNCH(kf, dim3(gx, (unsigned) a.T, 1u), dim3(256u), qlds, reinterpret_cast<q4g_stream_t>(stream), a);
    Q4G_CHECK(Q4G(GetLastError)());
    return true;
#else
    (void) stream;
    (void) a;
    return false;
#endif
}

void * dev_alloc(int device_id, size_t bytes) {
    void * p = nullptr;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Malloc)(&p, bytes ? bytes : 1u));
    return p;
}

void dev_free(int device_id, void * ptr) {
    if (ptr == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Free)(ptr));
}

void h2d(int device_id, void * dst, const void * src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyHostToDevice)));
    Q4G_CHECK(Q4G(StreamSynchronize)(nullptr));
}

void d2h(int device_id, void * dst, const void * src, size_t bytes) {
    if (bytes == 0u) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(Memcpy)(dst, src, bytes, Q4G(MemcpyDeviceToHost)));
}

void dev_sync(int device_id) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(DeviceSynchronize)());
}

void * stream_create(int device_id) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_stream_t s = nullptr;
    Q4G_CHECK(Q4G(StreamCreateWithFlags)(&s, Q4G(StreamNonBlocking)));
    return reinterpret_cast<void *>(s);
}

void stream_destroy(int device_id, void * stream) {
    if (stream == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(StreamDestroy)(reinterpret_cast<q4g_stream_t>(stream)));
}

void stream_sync(int device_id, void * stream) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(StreamSynchronize)(reinterpret_cast<q4g_stream_t>(stream)));
}

void graph_begin(int device_id, void * stream) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(StreamBeginCapture)(reinterpret_cast<q4g_stream_t>(stream), Q4G(StreamCaptureModeThreadLocal)));
}

void * graph_end(int device_id, void * stream) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    q4g_graph_t g = nullptr;
    Q4G_CHECK(Q4G(StreamEndCapture)(reinterpret_cast<q4g_stream_t>(stream), &g));
    q4g_graph_exec_t exec = nullptr;
    try {
        Q4G_CHECK(q4g_graph_instantiate(&exec, g));
    } catch (...) {
        (void) Q4G(GraphDestroy)(g);
        throw;
    }
    (void) Q4G(GraphDestroy)(g);
    return reinterpret_cast<void *>(exec);
}

void graph_launch(int device_id, void * graph_exec, void * stream) {
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(GraphLaunch)(reinterpret_cast<q4g_graph_exec_t>(graph_exec),
                               reinterpret_cast<q4g_stream_t>(stream)));
}

void graph_destroy(int device_id, void * graph_exec) {
    if (graph_exec == nullptr) return;
    Q4G_CHECK(Q4G(SetDevice)(device_id));
    Q4G_CHECK(Q4G(GraphExecDestroy)(reinterpret_cast<q4g_graph_exec_t>(graph_exec)));
}

}  // namespace maya::rdna_h41i
