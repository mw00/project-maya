// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4g_fitq.cu - CUDA, HIP, and CPU-emulation launchers for FITQ 1.0 kernels:
//   - Canonical exact FP32 (--repeatable): gpu/q4k_fitq_canon.h
//   - Fast A8 dp4a decode/verify & fallback GEMM: gpu/q4k_fitq_rot_a8.h, gpu/q4k_fitq_dp4a.h
//   - Fast CUDA Volta/Turing/Ampere+ FP16 Tensor Core prefill (sm_70..120): gpu/q4k_fitq_tc_f16.h
//   - Fast AMD HIP INT8 WMMA/MFMA prefill (RDNA3/3.5/4, CDNA2/3/4, dp4a fallback): gpu/q4k_fitq_mma_amd.h
// Never uses Q4_WARP; sizes grids, split-K, and L2 swizzle from q4_gpu_caps.

#include "q4g_ctx.h"
#include "q4k_fitq_amd_dec.h"
#include "q4k_fitq_amd_rot.h"
#include "q4k_fitq_canon.h"
#include "q4k_fitq_cu_dec.h"
#include "q4k_fitq_dp4a.h"
#include "q4k_fitq_mma_amd.h"
#include "q4k_fitq_rot_a8.h"
#include "q4k_fitq_tc_f16.h"

#include <algorithm>
#include <mutex>
#include <string>

namespace {

// ----------------------------------------------------------------------------------------------------------------
// Canonical (--repeatable) entry points

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_rot_in_entry(const q4a_fitq_rot a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_in<q4k_fitq_nt>(q4_item(), lds, a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_mm_canon_entry(const q4a_fitq_mm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_mm_canon<q4k_fitq_nt, TC>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_moe_mat_entry(const q4a_fitq_moe_mat a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_moe_mat_canon<q4k_fitq_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_moe_swiglu_entry(const q4a_fitq_moe_post a) {
    q4k_fitq_moe_swiglu<q4k_fitq_nt>(q4_item(), nullptr, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_moe_down_comb_entry(const q4a_fitq_moe_post a) {
    q4k_fitq_moe_down_comb<q4k_fitq_nt>(q4_item(), nullptr, a);
}

// ----------------------------------------------------------------------------------------------------------------
// Fast A8 dp4a + Volta/Turing/Ampere+ FP16 TC entry points

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_rot_a8_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_a8<q4k_fitq_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_rot_a8_w512_entry(const q4a_fitq_rot_a8 a) {
    q4k_fitq_rot_a8_w512<q4k_fitq_nt>(q4_item(), nullptr, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_quant_row_a8_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_quant_row_a8<q4k_fitq_nt>(q4_item(), lds, a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_dp4a_nt) q4g_fitq_dp4a_entry(const q4a_fitq_dp4a a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_dp4a_mm<q4k_fitq_dp4a_nt, TC>(q4_item(), lds, a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_dp4a_nt) q4g_fitq_dp4a_blk128_entry(const q4a_fitq_dp4a a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_dp4a_blk128<q4k_fitq_dp4a_nt, TC>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_fin_nt) q4g_fitq_fin_entry(const q4a_fitq_fin a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_a8_finalize<q4k_fitq_fin_nt>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_cu_slab_nt) q4g_fitq_cu_slab128_entry(const q4a_fitq_cu_dec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_cu_slab128<q4k_fitq_cu_slab_nt, TC>(q4_item(), lds, a);
}

struct q4g_fitq_cu_splitk_buf {
    static constexpr int32_t max_slabs = 2048;
    static constexpr int32_t max_tc    = 8;
    int32_t *                acc_i32   = nullptr;
    uint32_t *               done_cnt  = nullptr;
};

q4g_fitq_cu_splitk_buf q4g_fitq_cu_get_splitk() {
    static std::mutex             mu;
    static q4g_fitq_cu_splitk_buf bufs[16];
    int                           dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) {
        return {};
    }
    std::lock_guard<std::mutex> lk(mu);
    auto &                      b = bufs[dev];
    if (b.acc_i32 == nullptr) {
        const size_t acc_bytes =
            (size_t) q4g_fitq_cu_splitk_buf::max_slabs * (size_t) q4g_fitq_cu_splitk_buf::max_tc * 128u * sizeof(int32_t);
        const size_t cnt_bytes = (size_t) q4g_fitq_cu_splitk_buf::max_slabs * sizeof(uint32_t);
        if (cudaMalloc(&b.acc_i32, acc_bytes) != cudaSuccess || cudaMalloc(&b.done_cnt, cnt_bytes) != cudaSuccess) {
            if (b.acc_i32 != nullptr) {
                (void) cudaFree(b.acc_i32);
                b.acc_i32 = nullptr;
            }
            if (b.done_cnt != nullptr) {
                (void) cudaFree(b.done_cnt);
                b.done_cnt = nullptr;
            }
            return {};
        }
        (void) cudaMemset(b.acc_i32, 0, acc_bytes);
        (void) cudaMemset(b.done_cnt, 0, cnt_bytes);
    }
    return b;
}

void q4g_fitq_check_err(const char * what);

void q4g_fitq_cu_launch_slab128(q4g_stream_t s, const q4a_fitq_cu_dec & arg, int32_t tc, unsigned gx, unsigned gy,
                                unsigned gz) {
    const dim3   nt((unsigned) q4k_fitq_cu_slab_nt);
    const dim3   grid(gx, gy, gz);
    const size_t lds = q4k_fitq_cu_slab_lds(tc);
    void (*k)(const q4a_fitq_cu_dec) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_cu_slab128_entry<1>; break;
        case 2: k = &q4g_fitq_cu_slab128_entry<2>; break;
        case 4: k = &q4g_fitq_cu_slab128_entry<4>; break;
        default: k = &q4g_fitq_cu_slab128_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_cu_slab128");
}

template <int STR, bool FOLD>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_tc_nt) q4g_fitq_tc_f16_entry(const q4a_fitq_tc_f16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_tc_f16_gemm_impl<q4k_fitq_tc_nt, STR, FOLD>(q4_item(), lds, a);
}

void q4g_fitq_ensure_tc_smem(int32_t str, size_t lds) {
    static uint32_t set_mask[2] = {0u, 0u};
    int             dev         = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        return;
    }
    const int      idx = (str == 72) ? 1 : 0;
    const uint32_t bit = 1u << (unsigned) dev;
    if ((set_mask[idx] & bit) == 0u) {
        if (str == 72) {
            (void) cudaFuncSetAttribute(q4g_fitq_tc_f16_entry<72, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) lds);
            (void) cudaFuncSetAttribute(q4g_fitq_tc_f16_entry<72, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) lds);
        } else {
            (void) cudaFuncSetAttribute(q4g_fitq_tc_f16_entry<64, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) lds);
            (void) cudaFuncSetAttribute(q4g_fitq_tc_f16_entry<64, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) lds);
        }
        (void) cudaGetLastError();
        set_mask[idx] |= bit;
    }
}

void q4g_fitq_launch_tc_f16(q4g_stream_t s, const q4a_fitq_tc_f16 & ta, dim3 grid, const q4_gpu_caps * caps) {
    const int32_t str = q4k_fitq_tc_plan_str(caps);
    const size_t  lds = q4k_fitq_tc_f16_lds_str(str);
    q4g_fitq_ensure_tc_smem(str, lds);
    const dim3 nt((unsigned) q4k_fitq_tc_nt);
    void (*k)(const q4a_fitq_tc_f16) = nullptr;
    if (str == 72) {
        k = (ta.mm.w.n_in <= 1024) ? &q4g_fitq_tc_f16_entry<72, false> : &q4g_fitq_tc_f16_entry<72, true>;
    } else {
        k = (ta.mm.w.n_in <= 1024) ? &q4g_fitq_tc_f16_entry<64, false> : &q4g_fitq_tc_f16_entry<64, true>;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, ta);
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_nt) q4g_fitq_mma_amd_entry(const q4a_fitq_mma_amd a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_mma_amd_gemm<q4k_fitq_amd_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_nt) q4g_fitq_amd_deq_w_i8_entry(const q4a_fitq_amd_deq_w a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_deq_w_i8<q4k_fitq_amd_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_nt) q4g_fitq_mma_amd_dense128x128_entry(const q4a_fitq_mma_amd a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_mma_amd_dense128x128<q4k_fitq_amd_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_nt) q4g_fitq_mma_amd_slab128_entry(const q4a_fitq_mma_amd a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_mma_amd_slab128<q4k_fitq_amd_nt>(q4_item(), lds, a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_plain8_rot1_entry(const q4a_fitq_amd_dec a) {
    q4k_fitq_amd_plain8_rot1<q4k_fitq_amd_dec_nt, TC>(q4_item(), a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_slab128_entry(const q4a_fitq_amd_dec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_slab128<q4k_fitq_amd_dec_nt, TC>(q4_item(), lds, a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec512_nt) q4g_fitq_amd_dec512_entry(const q4a_fitq_amd_dec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_dec512<q4k_fitq_amd_dec512_nt, TC>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_rot_nt) q4g_fitq_amd_rot512_entry(const q4a_fitq_rot_a8 a) {
    q4k_fitq_amd_rot512<q4k_fitq_amd_rot_nt>(q4_item(), a);
}

template <int K_FIXED>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_rot_nt) q4g_fitq_amd_rot_wide_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_rot_wide<q4k_fitq_amd_rot_nt, K_FIXED>(q4_item(), lds, a);
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// Helpers

void q4g_fitq_check_err(const char * what) {
    const q4g_error_t e = Q4G(GetLastError)();
    if (e != Q4G(Success)) {
        throw q4::error(std::string("GPU backend: ") + what + " (FITQ) failed: " + Q4G(GetErrorString)(e));
    }
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// Per-backend-instance pre-zeroed split-K workspace bound via RAII from gpu_backend (no static hipMalloc).
struct q4g_fitq_amd_sk {
    int32_t *  acc_i32   = nullptr;
    uint32_t * done_cnt  = nullptr;
    int32_t    max_slabs = 0;
    int32_t    max_tc    = 0;
};

thread_local q4g_fitq_amd_sk g_q4g_fitq_amd_sk{};

q4g_fitq_amd_sk q4g_fitq_amd_cur_sk() {
    return g_q4g_fitq_amd_sk;
}

void q4g_fitq_amd_launch_rot1(q4g_stream_t s, const q4a_fitq_amd_dec & arg, int32_t tc, unsigned gx, unsigned gy) {
    const dim3 nt((unsigned) q4k_fitq_amd_dec_nt);
    const dim3 grid(gx, gy, 1u);
    void (*k)(const q4a_fitq_amd_dec) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_amd_plain8_rot1_entry<1>; break;
        case 2: k = &q4g_fitq_amd_plain8_rot1_entry<2>; break;
        case 4: k = &q4g_fitq_amd_plain8_rot1_entry<4>; break;
        default: k = &q4g_fitq_amd_plain8_rot1_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, 0, s, arg);
    q4g_fitq_check_err("fitq_amd_plain8_rot1");
}

void q4g_fitq_amd_launch_slab128(q4g_stream_t s, const q4a_fitq_amd_dec & arg, int32_t tc, unsigned gx, unsigned gy,
                                 unsigned gz) {
    const dim3   nt((unsigned) q4k_fitq_amd_dec_nt);
    const dim3   grid(gx, gy, gz);
    const size_t lds = q4k_fitq_amd_dec_lds(tc);
    void (*k)(const q4a_fitq_amd_dec) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_amd_slab128_entry<1>; break;
        case 2: k = &q4g_fitq_amd_slab128_entry<2>; break;
        case 4: k = &q4g_fitq_amd_slab128_entry<4>; break;
        default: k = &q4g_fitq_amd_slab128_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_amd_slab128");
}

void q4g_fitq_amd_launch_dec512(q4g_stream_t s, const q4a_fitq_amd_dec & arg, int32_t tc, unsigned gx, unsigned gy) {
    const dim3   nt((unsigned) q4k_fitq_amd_dec512_nt);
    const dim3   grid(gx, gy, 1u);
    const size_t lds = q4k_fitq_amd_dec512_lds(tc);
    void (*k)(const q4a_fitq_amd_dec) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_amd_dec512_entry<1>; break;
        case 2: k = &q4g_fitq_amd_dec512_entry<2>; break;
        case 4: k = &q4g_fitq_amd_dec512_entry<4>; break;
        default: k = &q4g_fitq_amd_dec512_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_amd_dec512");
}

size_t q4g_fitq_amd_smem_lim(const q4_gpu_caps * caps) {
    return (caps != nullptr && caps->smem_per_block > 0 && caps->smem_per_block < Q4_LDS_MAX) ? caps->smem_per_block
                                                                                              : (size_t) Q4_LDS_MAX;
}

int32_t q4g_fitq_amd_mma_min_t(const q4_gpu_caps * caps) {
    static const int32_t env_v = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_FITQ_MMA_MIN_T");
        return (e != nullptr && *e != '\0') ? std::atoi(e) : 0;
    }();
    if (env_v > 0) {
        return env_v;
    }
    return (caps != nullptr && caps->warp > 0) ? caps->warp : 32;
}

// Resolve split-K buffer + planned ks for AMD slab128: prefers per-backend pre-zeroed workspace; falls back to
// transient scratch + async memset when called standalone without a backend-bound workspace.
template <typename Bump>
int32_t q4g_fitq_amd_prepare_splitk(q4g_stream_t s, int32_t N, int32_t n_slots, int32_t K, int32_t tc, int32_t gz,
                                    const q4_gpu_caps * caps, Bump & bp, int32_t *& acc_out, uint32_t *& cnt_out) {
    const int32_t n_slabs_total = (N / 128) * n_slots * gz;
    const auto    sk            = q4g_fitq_amd_cur_sk();
    if (sk.acc_i32 != nullptr && sk.done_cnt != nullptr && sk.max_tc >= tc) {
        const int32_t max_sl = sk.max_slabs / std::max(gz, 1);
        const int32_t ks_amd = q4k_fitq_amd_plan_ks(N, n_slots, K, tc, caps, max_sl);
        if (ks_amd > 1) {
            acc_out = sk.acc_i32;
            cnt_out = sk.done_cnt;
            return ks_amd;
        }
        acc_out = nullptr;
        cnt_out = nullptr;
        return 1;
    }
    const uint64_t rem    = bp.cap > bp.pos ? (bp.cap - bp.pos) : 0ull;
    const uint64_t per_sl = (uint64_t) tc * 128ull + 4ull;
    const int32_t  max_sl =
        per_sl > 0ull ? (int32_t) (std::min<uint64_t>(65536ull, rem / per_sl) / (uint64_t) std::max(gz, 1)) : 0;
    const int32_t ks_amd = q4k_fitq_amd_plan_ks(N, n_slots, K, tc, caps, max_sl);
    if (ks_amd > 1) {
        const uint64_t acc_n = (uint64_t) n_slabs_total * (uint64_t) tc * 128ull;
        const uint64_t cnt_n = (uint64_t) n_slabs_total;
        acc_out              = bp.template take<int32_t>(acc_n);
        cnt_out              = bp.template take<uint32_t>(cnt_n);
        if (acc_out == nullptr || cnt_out == nullptr) {
            acc_out = nullptr;
            cnt_out = nullptr;
            return 1;
        }
        (void) hipMemsetAsync(acc_out, 0, (size_t) acc_n * sizeof(int32_t), s);
        (void) hipMemsetAsync(cnt_out, 0, (size_t) cnt_n * sizeof(uint32_t), s);
        return ks_amd;
    }
    acc_out = nullptr;
    cnt_out = nullptr;
    return 1;
}
#endif

void q4g_fitq_launch_mm_tc(q4g_stream_t s, const q4a_fitq_mm & arg, int32_t tc, unsigned gx, unsigned gy, size_t lds) {
    const dim3 nt((unsigned) q4k_fitq_nt);
    const dim3 grid(gx, gy, 1u);
    void (*k)(const q4a_fitq_mm) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_mm_canon_entry<1>; break;
        case 2: k = &q4g_fitq_mm_canon_entry<2>; break;
        case 4: k = &q4g_fitq_mm_canon_entry<4>; break;
        default: k = &q4g_fitq_mm_canon_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_mm_canon");
}

void q4g_fitq_launch_dp4a_tc(q4g_stream_t s, const q4a_fitq_dp4a & arg, int32_t tc, unsigned gx, unsigned gy,
                             unsigned gz) {
    const dim3   nt((unsigned) q4k_fitq_dp4a_nt);
    const dim3   grid(gx, gy, gz);
    const size_t lds = q4k_fitq_dp4a_lds();
    void (*k)(const q4a_fitq_dp4a) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_dp4a_entry<1>; break;
        case 2: k = &q4g_fitq_dp4a_entry<2>; break;
        case 4: k = &q4g_fitq_dp4a_entry<4>; break;
        default: k = &q4g_fitq_dp4a_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_dp4a");
}

void q4g_fitq_launch_dp4a_blk128_tc(q4g_stream_t s, const q4a_fitq_dp4a & arg, int32_t tc, unsigned gx, unsigned gy) {
    const dim3   nt((unsigned) q4k_fitq_dp4a_nt);
    const dim3   grid(gx, gy, 1u);
    const size_t lds = q4k_fitq_dp4a_lds();
    void (*k)(const q4a_fitq_dp4a) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_dp4a_blk128_entry<1>; break;
        case 2: k = &q4g_fitq_dp4a_blk128_entry<2>; break;
        case 4: k = &q4g_fitq_dp4a_blk128_entry<4>; break;
        default: k = &q4g_fitq_dp4a_blk128_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_dp4a_blk128");
}

void q4g_fitq_check_w(const q4_wdesc & w, const char * who) {
    if (w.type != q4::T_FITQ || w.fitq == nullptr) {
        throw q4::error(std::string(who) + ": expected T_FITQ weight with device slice descriptors");
    }
    if (w.n_in <= 0 || w.n_out <= 0 || (w.n_in & 15) != 0 || (w.n_out & 15) != 0) {
        throw q4::error(std::string(who) + ": FITQ matrix dimensions must be positive multiples of 16");
    }
}

uint64_t q4g_fitq_align4(uint64_t n) {
    return (n + 3ull) & ~3ull;
}

// Scratch bump allocator in 32-bit float units (every pointer 16-byte aligned).
struct q4g_fitq_bump {
    float *  base = nullptr;
    uint64_t cap  = 0;
    uint64_t pos  = 0;

    template <class T>
    T * take(uint64_t count) {
        const uint64_t bytes  = count * sizeof(T);
        const uint64_t floats = q4g_fitq_align4((bytes + 3ull) / 4ull);
        if (pos + floats > cap) {
            return nullptr;
        }
        T * ptr = reinterpret_cast<T *>(base + pos);
        pos += floats;
        return ptr;
    }
};

bool q4g_fitq_has_tc_f16(const q4_gpu_caps * caps) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return caps != nullptr && caps->cc >= 70;
#else
    (void) caps;
    return false;
#endif
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
bool q4g_fitq_has_mma_amd() {
    return true;
}
#endif

// Launch Stage 1 (rot_a8): uses single-pass fused kernel when K <= 4096, else 2-pass rot_in + quant_row_a8.
void q4g_fitq_run_rot_a8(q4g_stream_t s, const q4a_fitq_rot_a8 & ra, int32_t rot_in, int32_t n_rows, unsigned gx,
                         float * xrot_tmp, const q4_gpu_caps * caps) {
    const dim3 nt((unsigned) q4k_fitq_nt);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (ra.xh == nullptr && rot_in == ra.K &&
        (ra.K == 512 || ra.K == 1024 || ra.K == 2048 || ra.K == 4096 || ra.K == 8192)) {
        if (ra.K == 512) {
            const int32_t warp = (caps != nullptr && caps->warp > 0) ? caps->warp : 32;
            const int32_t nw   = q4k_fitq_amd_rot_nt / warp;
            const dim3    grid = (ra.mode == 2) ? dim3(gx, (unsigned) (64 / nw), 1u)
                                                : dim3((gx + (unsigned) nw - 1u) / (unsigned) nw, 1u, 1u);
            Q4_LAUNCH(q4g_fitq_amd_rot512_entry, grid, dim3((unsigned) q4k_fitq_amd_rot_nt), 0, s, ra);
            q4g_fitq_check_err("fitq_amd_rot512");
            return;
        }
        const size_t lds = q4k_fitq_amd_rot_lds(ra.K);
        if (lds <= q4g_fitq_amd_smem_lim(caps)) {
            const dim3 grid = (ra.mode == 2) ? dim3(gx, 64u, 1u) : dim3(gx, 1u, 1u);
            if (ra.K == 1024) {
                Q4_LAUNCH(q4g_fitq_amd_rot_wide_entry<1024>, grid, dim3((unsigned) q4k_fitq_amd_rot_nt), lds, s, ra);
            } else if (ra.K == 2048) {
                Q4_LAUNCH(q4g_fitq_amd_rot_wide_entry<2048>, grid, dim3((unsigned) q4k_fitq_amd_rot_nt), lds, s, ra);
            } else if (ra.K == 4096) {
                Q4_LAUNCH(q4g_fitq_amd_rot_wide_entry<4096>, grid, dim3((unsigned) q4k_fitq_amd_rot_nt), lds, s, ra);
            } else {
                Q4_LAUNCH(q4g_fitq_amd_rot_wide_entry<8192>, grid, dim3((unsigned) q4k_fitq_amd_rot_nt), lds, s, ra);
            }
            q4g_fitq_check_err("fitq_amd_rot_wide");
            return;
        }
    }
#else
    if (ra.xh == nullptr && ra.K == 512 && rot_in == 512 && caps != nullptr && caps->warp == 32) {
        const dim3 grid = (ra.mode == 2) ? dim3(gx, 8u, 1u) : dim3((gx + 7u) / 8u, 1u, 1u);
        Q4_LAUNCH(q4g_fitq_rot_a8_w512_entry, grid, nt, 0, s, ra);
        q4g_fitq_check_err("fitq_rot_a8_w512");
        return;
    }
#endif
    if (ra.K <= q4k_fitq_a8_max_fused_k) {
        const dim3 grid = (ra.mode == 2) ? dim3(gx, 64u, 1u) : dim3(gx, 1u, 1u);
        Q4_LAUNCH(q4g_fitq_rot_a8_entry, grid, nt, q4k_fitq_rot_a8_lds(ra.K, q4k_fitq_nt), s, ra);
        q4g_fitq_check_err("fitq_rot_a8");
        return;
    }
    const int32_t rot_by = rot_in > 1 ? (ra.K / rot_in) : ((ra.K + q4k_fitq_nt - 1) / q4k_fitq_nt);
    q4a_fitq_rot  r0{};
    r0.x      = ra.x;
    r0.y      = xrot_tmp;
    r0.fitq   = ra.fitq;
    r0.cols   = ra.cols;
    r0.tiles  = ra.tiles;
    r0.sel    = ra.sel;
    r0.K      = ra.K;
    r0.ldx    = ra.ldx;
    r0.T      = ra.T;
    r0.t0     = ra.t0;
    r0.k0     = ra.k0;
    r0.k_il   = ra.k_il;
    r0.lsel   = ra.lsel;
    r0.rot_in = rot_in;
    r0.mode   = ra.mode;
    Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3(gx, (unsigned) rot_by, 1u), nt, q4k_fitq_rot_lds(rot_in), s, r0);
    q4g_fitq_check_err("fitq_rot_in_a8");

    q4a_fitq_rot_a8 q1 = ra;
    q1.xrot_in         = xrot_tmp;
    q1.T               = n_rows;
    Q4_LAUNCH(q4g_fitq_quant_row_a8_entry, dim3((unsigned) n_rows, 1u, 1u), nt, q4k_fitq_quant_row_lds(q4k_fitq_nt), s,
              q1);
    q4g_fitq_check_err("fitq_quant_row_a8");
}

void q4g_fitq_mm_fast(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                      const q4_gpu_caps * caps) {
    const int32_t K        = a.w.n_in;
    const int32_t N        = a.w.n_out;
    const int32_t rot_in   = a.w.fitq_rot_in > 1 ? a.w.fitq_rot_in : 1;
    const int32_t rot_out  = a.w.fitq_rot_out > 1 ? a.w.fitq_rot_out : 1;
    const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t n_blocks = N / blk_rows;
    const int32_t n_strips = N / 16;
    // Integer-exact FP16 TC matches dp4a bit-for-bit; cu_slab128 handles T <= 16 (coalesced plain8 + fused slab128),
    // while TC GEMM takes over above T = 16 and for grouped MoE prefill.
    const int32_t eff_cu = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 1;
    (void) eff_cu;
    const bool    use_tc = q4g_fitq_has_tc_f16(caps) && (a.tiles != nullptr || a.T > 16);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    const size_t  hip_smem_lim = q4g_fitq_amd_smem_lim(caps);
    const int32_t hip_mma_min  = q4g_fitq_amd_mma_min_t(caps);
    const bool    use_hip_raw  = q4g_fitq_has_mma_amd() && (a.tiles != nullptr || a.T > hip_mma_min);
    const bool    use_hip_fused =
        use_hip_raw && rot_out == 128 && (N & 127) == 0 && (K & 63) == 0 &&
        hip_smem_lim >= q4k_fitq_mma_amd_slab128_lds();
    const bool use_hip = use_hip_fused || (use_hip_raw && hip_smem_lim >= q4k_fitq_mma_amd_lds());
#else
    const bool use_hip       = false;
    const bool use_hip_fused = false;
#endif
    const bool use_mma = use_tc || use_hip;
    const bool big_k   = K > q4k_fitq_a8_max_fused_k;

    if (a.tiles == nullptr) {
        // 2-D dense fast path: dp4a for T <= 32, matrix-unit GEMM (CUDA integer-exact FP16 TC or HIP INT8 WMMA/MFMA) for T > 32.
        const uint64_t per_row_act =
            q4g_fitq_align4((uint64_t) (K / 4)) + (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull;
        const bool     tc_fused  = use_tc && (rot_out <= 1 || (rot_out == 128 && (N & 127) == 0));
        const bool     need_part = use_tc ? !tc_fused : (use_hip ? (rot_out > 1 && !use_hip_fused) : true);
        const uint64_t per_row   = per_row_act + (need_part ? q4g_fitq_align4((uint64_t) N) : 0ull);
        if (scratch == nullptr || scratch_floats < per_row + 64ull) {
            throw q4::error("q4g_fitq_mm_fast: insufficient FITQ device scratch");
        }
        float *   act_scratch = scratch;
        uint64_t  act_floats  = scratch_floats;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        uint64_t  w_i8_floats = 0;
        int32_t * w_i8_buf    = nullptr;
        constexpr int32_t hip_dense_tn = 128;  // N-tile width of dense128x128 (at least one full output tile)
        if (use_hip_fused && a.T >= hip_dense_tn && (K & 127) == 0 &&
            hip_smem_lim >= q4k_fitq_mma_amd_dense128x128_lds()) {
            const uint64_t need_w = q4g_fitq_align4((uint64_t) N * (uint64_t) (K / 4));
            if (scratch_floats >= need_w + (uint64_t) hip_dense_tn * per_row_act + 128ull) {
                w_i8_floats = need_w;
                w_i8_buf    = reinterpret_cast<int32_t *>(scratch);
                act_scratch = scratch + w_i8_floats;
                act_floats  = scratch_floats - w_i8_floats;
                q4a_fitq_amd_deq_w dw{};
                dw.w    = a.w;
                dw.w_i8 = w_i8_buf;
                Q4_LAUNCH(q4g_fitq_amd_deq_w_i8_entry, dim3((unsigned) (N / 16), (unsigned) ((K + 255) / 256), 1u),
                          dim3((unsigned) q4k_fitq_amd_nt), q4k_fitq_amd_deq_w_lds(), s, dw);
                q4g_fitq_check_err("fitq_amd_deq_w_i8");
            }
        }
#endif
        // Bound chunk size from pre-budgeted scratch capacity; keep T <= 32 unchunked for verify invariance.
        int32_t max_t = (int32_t) std::min<uint64_t>((uint64_t) a.T, (act_floats - 64ull) / per_row);
        if (a.T <= 32 && max_t > 32) {
            max_t = 32;
        } else if (tc_fused && max_t > 2048) {
            max_t = 2048;
        } else if (!tc_fused && !use_hip_fused && max_t > 256) {
            max_t = 256;
        }
        if (max_t < 1) {
            max_t = 1;
        }
        // For T <= 32, cap ks using T_ref = 32 so ks NEVER varies between T=1 and verify windows (T*hc <= 32).
        const uint64_t part_cap_32 =
            act_floats > (32ull * per_row_act + 64ull) ? (act_floats - 32ull * per_row_act - 64ull) : 0ull;
        const int32_t ks_dec = (!use_mma && a.T <= 32) ? q4k_fitq_plan_ks(N, 1, K, caps, part_cap_32, 32) : 1;

        for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
            const int32_t tn = std::min(max_t, a.T - t0);
            q4g_fitq_bump bp{act_scratch, act_floats, 0};
            int32_t *     xq       = bp.take<int32_t>((uint64_t) tn * (uint64_t) (K / 4));
            float *       x_scale  = bp.take<float>((uint64_t) tn);
            int32_t *     x_sum    = bp.take<int32_t>((uint64_t) tn);
            float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) tn * (uint64_t) K) : nullptr;

            q4a_fitq_rot_a8 ra{};
            ra.x       = a.x;
            ra.xq      = xq;
            ra.x_scale = x_scale;
            ra.x_sum   = x_sum;
            ra.xh      = nullptr;
            ra.fitq    = a.w.fitq;
            ra.cols    = a.cols;
            ra.K       = K;
            ra.ldx     = a.ldx;
            ra.T       = tn;
            ra.t0      = t0;
            ra.mode    = 0;
            q4g_fitq_run_rot_a8(s, ra, rot_in, tn, (unsigned) tn, xrot_tmp, caps);

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (use_tc) {
                const bool    direct_out = tc_fused;
                float *       part_f32   = direct_out ? nullptr : bp.take<float>((uint64_t) tn * (uint64_t) N);
                const int32_t gm         = q4k_fitq_plan_swizzle(K, caps);
                const int32_t n_m        = (N + 127) / 128;
                const int32_t n_n        = (tn + 63) / 64;
                q4a_fitq_tc_f16 ta{};
                ta.mm         = a;
                ta.xq         = xq;
                ta.x_scale    = x_scale;
                ta.x_sum      = x_sum;
                ta.part_f32   = part_f32;
                ta.t_off      = t0;
                ta.t_count    = tn;
                ta.gm         = gm;
                ta.grouped    = 0;
                ta.direct_out = direct_out ? 1 : 0;
                q4g_fitq_launch_tc_f16(s, ta, dim3((unsigned) (n_m * n_n), 1u, 1u), caps);
                q4g_fitq_check_err("fitq_tc_f16");
                if (!direct_out) {
                    q4a_fitq_fin fa{};
                    fa.mm         = a;
                    fa.part_f32   = part_f32;
                    fa.t_off      = t0;
                    fa.t_count    = tn;
                    fa.ks         = 1;
                    fa.total_rows = tn;
                    fa.blk_rows   = blk_rows;
                    fa.mode       = 0;
                    Q4_LAUNCH(q4g_fitq_fin_entry, dim3((unsigned) n_blocks, (unsigned) tn, 1u),
                              dim3((unsigned) q4k_fitq_fin_nt), q4k_fitq_fin_lds(blk_rows), s, fa);
                    q4g_fitq_check_err("fitq_tc_f16_fin");
                }
                continue;
            }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (use_hip) {
                if (use_hip_fused) {
                    const int32_t gm  = q4k_fitq_plan_swizzle(K, caps);
                    const int32_t n_m = N / 128;
                    q4a_fitq_mma_amd ha{};
                    ha.mm         = a;
                    ha.xq         = xq;
                    ha.x_scale    = x_scale;
                    ha.x_sum      = x_sum;
                    ha.w_i8       = w_i8_buf;
                    ha.t_off      = t0;
                    ha.t_count    = tn;
                    ha.gm         = gm;
                    ha.grouped    = 0;
                    ha.direct_out = 1;
                    if (w_i8_buf != nullptr && tn >= 128) {
                        const int32_t n_n = (tn + 127) / 128;
                        Q4_LAUNCH(q4g_fitq_mma_amd_dense128x128_entry, dim3((unsigned) (n_m * n_n), 1u, 1u),
                                  dim3((unsigned) q4k_fitq_amd_nt), q4k_fitq_mma_amd_dense128x128_lds(), s, ha);
                        q4g_fitq_check_err("fitq_mma_amd_dense128x128");
                    } else {
                        const int32_t n_n = (tn + 63) / 64;
                        Q4_LAUNCH(q4g_fitq_mma_amd_slab128_entry, dim3((unsigned) (n_m * n_n), 1u, 1u),
                                  dim3((unsigned) q4k_fitq_amd_nt), q4k_fitq_mma_amd_slab128_lds(), s, ha);
                        q4g_fitq_check_err("fitq_mma_amd_slab128");
                    }
                    continue;
                }
                const bool    direct_out = (rot_out <= 1);
                float *       part_f32   = direct_out ? nullptr : bp.take<float>((uint64_t) tn * (uint64_t) N);
                const int32_t gm         = q4k_fitq_plan_swizzle(K, caps);
                const int32_t n_m        = (N + 63) / 64;
                const int32_t n_n        = (tn + 63) / 64;
                q4a_fitq_mma_amd ha{};
                ha.mm         = a;
                ha.xq         = xq;
                ha.x_scale    = x_scale;
                ha.x_sum      = x_sum;
                ha.part_f32   = part_f32;
                ha.t_off      = t0;
                ha.t_count    = tn;
                ha.gm         = gm;
                ha.grouped    = 0;
                ha.direct_out = direct_out ? 1 : 0;
                Q4_LAUNCH(q4g_fitq_mma_amd_entry, dim3((unsigned) (n_m * n_n), 1u, 1u),
                          dim3((unsigned) q4k_fitq_amd_nt), q4k_fitq_mma_amd_lds(), s, ha);
                q4g_fitq_check_err("fitq_mma_amd");
                if (!direct_out) {
                    q4a_fitq_fin fa{};
                    fa.mm         = a;
                    fa.part_f32   = part_f32;
                    fa.t_off      = t0;
                    fa.t_count    = tn;
                    fa.ks         = 1;
                    fa.total_rows = tn;
                    fa.blk_rows   = blk_rows;
                    fa.mode       = 0;
                    Q4_LAUNCH(q4g_fitq_fin_entry, dim3((unsigned) n_blocks, (unsigned) tn, 1u),
                              dim3((unsigned) q4k_fitq_fin_nt), q4k_fitq_fin_lds(blk_rows), s, fa);
                    q4g_fitq_check_err("fitq_mma_amd_fin");
                }
                continue;
            }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (!use_hip) {
                if (rot_out <= 1 && (K & 15) == 0) {
                    const int32_t    tc = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
                    q4a_fitq_amd_dec ha{};
                    ha.mm      = a;
                    ha.xq      = xq;
                    ha.x_scale = x_scale;
                    ha.x_sum   = x_sum;
                    ha.t_off   = t0;
                    ha.t_count = tn;
                    ha.ks      = 1;
                    ha.tc_cap  = tc;
                    ha.mode    = 0;
                    q4g_fitq_amd_launch_rot1(s, ha, tc, (unsigned) ((N + 31) / 32), (unsigned) ((tn + tc - 1) / tc));
                    continue;
                }
                if (rot_out == 128 && (N & 127) == 0 && (K & 15) == 0) {
                    const int32_t tc      = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
                    const int32_t n_slabs = N / 128;
                    const int32_t gz      = (tn + tc - 1) / tc;
                    if (n_slabs * gz >= eff_cu && hip_smem_lim >= q4k_fitq_amd_dec512_lds(tc)) {
                        q4a_fitq_amd_dec ha{};
                        ha.mm      = a;
                        ha.xq      = xq;
                        ha.x_scale = x_scale;
                        ha.x_sum   = x_sum;
                        ha.t_off   = t0;
                        ha.t_count = tn;
                        ha.ks      = 1;
                        ha.tc_cap  = tc;
                        ha.mode    = 0;
                        q4g_fitq_amd_launch_dec512(s, ha, tc, (unsigned) n_slabs, (unsigned) gz);
                        continue;
                    }
                    if (hip_smem_lim >= q4k_fitq_amd_dec_lds(tc)) {
                        int32_t *  acc_sk = nullptr;
                        uint32_t * cnt_sk = nullptr;
                        const int32_t ks_amd =
                            q4g_fitq_amd_prepare_splitk(s, N, 1, K, tc, gz, caps, bp, acc_sk, cnt_sk);
                        q4a_fitq_amd_dec ha{};
                        ha.mm       = a;
                        ha.xq       = xq;
                        ha.x_scale  = x_scale;
                        ha.x_sum    = x_sum;
                        ha.acc_i32  = acc_sk;
                        ha.done_cnt = cnt_sk;
                        ha.t_off    = t0;
                        ha.t_count  = tn;
                        ha.ks       = ks_amd;
                        ha.tc_cap   = tc;
                        ha.mode     = 0;
                        q4g_fitq_amd_launch_slab128(s, ha, tc, (unsigned) n_slabs, (unsigned) ks_amd, (unsigned) gz);
                        continue;
                    }
                }
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (!use_tc && (rot_out <= 1 || rot_out == 128) && (N & 127) == 0 && (K & 15) == 0) {
                const int32_t tc      = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
                const int32_t n_slabs = N / 128;
                const int32_t gz      = (tn + tc - 1) / tc;
                const auto    sk      = q4g_fitq_cu_get_splitk();
                const int32_t max_sl  = sk.acc_i32 != nullptr ? q4g_fitq_cu_splitk_buf::max_slabs : 0;
                const int32_t ks_cu =
                    (rot_out <= 1 && n_slabs >= eff_cu * 2) ? 1 : q4k_fitq_cu_plan_ks(N, gz, K, caps, max_sl);
                q4a_fitq_cu_dec ca{};
                ca.mm       = a;
                ca.xq       = xq;
                ca.x_scale  = x_scale;
                ca.x_sum    = x_sum;
                ca.acc_i32  = sk.acc_i32;
                ca.done_cnt = sk.done_cnt;
                ca.t_off    = t0;
                ca.t_count  = tn;
                ca.ks       = ks_cu;
                ca.mode     = 0;
                q4g_fitq_cu_launch_slab128(s, ca, tc, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) gz);
                continue;
            }
#endif
            const int32_t ks         = (a.T <= 32) ? ks_dec : 1;
            const bool    use_blk128 = q4k_fitq_use_blk128(N, 1, ks, rot_out, caps);
            const bool    direct_out = (ks == 1 && rot_out <= 1) || use_blk128;
            int32_t *     part_i32   = direct_out ? nullptr : bp.take<int32_t>((uint64_t) ks * (uint64_t) tn * (uint64_t) N);
            const int32_t tc         = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
            q4a_fitq_dp4a da{};
            da.mm         = a;
            da.xq         = xq;
            da.x_scale    = x_scale;
            da.x_sum      = x_sum;
            da.part_i32   = part_i32;
            da.t_off      = t0;
            da.t_count    = tn;
            da.ks         = ks;
            da.total_rows = tn;
            da.mode       = 0;
            da.direct_out = direct_out ? 1 : 0;
            if (use_blk128) {
                q4g_fitq_launch_dp4a_blk128_tc(s, da, tc, (unsigned) n_blocks, (unsigned) ((tn + tc - 1) / tc));
            } else {
                q4g_fitq_launch_dp4a_tc(s, da, tc, (unsigned) n_strips, (unsigned) ks, (unsigned) ((tn + tc - 1) / tc));
            }
            if (!direct_out) {
                q4a_fitq_fin fa{};
                fa.mm         = a;
                fa.part_i32   = part_i32;
                fa.x_scale    = x_scale;
                fa.x_sum      = x_sum;
                fa.t_off      = t0;
                fa.t_count    = tn;
                fa.ks         = ks;
                fa.total_rows = tn;
                fa.blk_rows   = blk_rows;
                fa.mode       = 0;
                Q4_LAUNCH(q4g_fitq_fin_entry, dim3((unsigned) n_blocks, (unsigned) tn, 1u),
                          dim3((unsigned) q4k_fitq_fin_nt), q4k_fitq_fin_lds(blk_rows), s, fa);
                q4g_fitq_check_err("fitq_dp4a_fin");
            }
        }
        return;
    }

    // Grouped MoE prefill (tiles != nullptr)
    if (a.n_tiles <= 0) {
        return;
    }
    const uint64_t per_tile_act =
        64ull * (q4g_fitq_align4((uint64_t) (K / 4)) + (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    const bool     direct_out =
        use_tc ? (rot_out <= 1 || (rot_out == 128 && (N & 127) == 0)) : ((use_hip && rot_out <= 1) || use_hip_fused);
    const uint64_t per_tile   = per_tile_act + (direct_out ? 0ull : 64ull * q4g_fitq_align4((uint64_t) N));
    if (scratch == nullptr || scratch_floats < per_tile + 64ull) {
        throw q4::error("q4g_fitq_mm_fast: insufficient FITQ device scratch for grouped prefill");
    }
    int32_t max_bt = (int32_t) std::min<uint64_t>((uint64_t) a.n_tiles, (scratch_floats - 64ull) / per_tile);
    if (max_bt < 1) {
        max_bt = 1;
    }
    for (int32_t t0 = 0; t0 < a.n_tiles; t0 += max_bt) {
        const int32_t bt       = std::min(max_bt, a.n_tiles - t0);
        const int32_t tot_rows = bt * 64;
        q4g_fitq_bump bp{scratch, scratch_floats, 0};
        int32_t *     xq       = bp.take<int32_t>((uint64_t) tot_rows * (uint64_t) (K / 4));
        float *       x_scale  = bp.take<float>((uint64_t) tot_rows);
        int32_t *     x_sum    = bp.take<int32_t>((uint64_t) tot_rows);
        float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) tot_rows * (uint64_t) K) : nullptr;

        q4a_fitq_rot_a8 ra{};
        ra.x       = a.x;
        ra.xq      = xq;
        ra.x_scale = x_scale;
        ra.x_sum   = x_sum;
        ra.xh      = nullptr;
        ra.fitq    = a.w.fitq;
        ra.cols    = a.cols;
        ra.tiles   = a.tiles;
        ra.K       = K;
        ra.ldx     = a.ldx;
        ra.T       = bt;
        ra.t0      = t0;
        ra.mode    = 2;
        q4g_fitq_run_rot_a8(s, ra, rot_in, tot_rows, (unsigned) bt, xrot_tmp, caps);

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (use_tc) {
            float *       part_f32 = direct_out ? nullptr : bp.take<float>((uint64_t) tot_rows * (uint64_t) N);
            const int32_t n_m      = (N + 127) / 128;
            q4a_fitq_tc_f16 ta{};
            ta.mm         = a;
            ta.xq         = xq;
            ta.x_scale    = x_scale;
            ta.x_sum      = x_sum;
            ta.part_f32   = part_f32;
            ta.t_off      = t0;
            ta.t_count    = bt;
            ta.grouped    = 1;
            ta.direct_out = direct_out ? 1 : 0;
            q4g_fitq_launch_tc_f16(s, ta, dim3((unsigned) n_m, (unsigned) bt, 1u), caps);
            q4g_fitq_check_err("fitq_tc_f16_grouped");
            if (!direct_out) {
                q4a_fitq_fin fa{};
                fa.mm         = a;
                fa.part_f32   = part_f32;
                fa.t_off      = t0;
                fa.t_count    = bt;
                fa.ks         = 1;
                fa.total_rows = tot_rows;
                fa.blk_rows   = blk_rows;
                fa.mode       = 2;
                Q4_LAUNCH(q4g_fitq_fin_entry, dim3((unsigned) n_blocks, (unsigned) bt, 1u),
                          dim3((unsigned) q4k_fitq_fin_nt), q4k_fitq_fin_lds(blk_rows), s, fa);
                q4g_fitq_check_err("fitq_tc_f16_grouped_fin");
            }
            continue;
        }
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (use_hip) {
            if (use_hip_fused) {
                const int32_t n_m = N / 128;
                q4a_fitq_mma_amd ha{};
                ha.mm         = a;
                ha.xq         = xq;
                ha.x_scale    = x_scale;
                ha.x_sum      = x_sum;
                ha.t_off      = t0;
                ha.t_count    = bt;
                ha.grouped    = 1;
                ha.direct_out = 1;
                Q4_LAUNCH(q4g_fitq_mma_amd_slab128_entry, dim3((unsigned) n_m, (unsigned) bt, 1u),
                          dim3((unsigned) q4k_fitq_amd_nt), q4k_fitq_mma_amd_slab128_lds(), s, ha);
                q4g_fitq_check_err("fitq_mma_amd_slab128_grouped");
                continue;
            }
            float *       part_f32 = direct_out ? nullptr : bp.take<float>((uint64_t) tot_rows * (uint64_t) N);
            const int32_t n_m      = (N + 63) / 64;
            q4a_fitq_mma_amd ha{};
            ha.mm         = a;
            ha.xq         = xq;
            ha.x_scale    = x_scale;
            ha.x_sum      = x_sum;
            ha.part_f32   = part_f32;
            ha.t_off      = t0;
            ha.t_count    = bt;
            ha.grouped    = 1;
            ha.direct_out = direct_out ? 1 : 0;
            Q4_LAUNCH(q4g_fitq_mma_amd_entry, dim3((unsigned) n_m, (unsigned) bt, 1u),
                      dim3((unsigned) q4k_fitq_amd_nt), q4k_fitq_mma_amd_lds(), s, ha);
            q4g_fitq_check_err("fitq_mma_amd_grouped");
            if (!direct_out) {
                q4a_fitq_fin fa{};
                fa.mm         = a;
                fa.part_f32   = part_f32;
                fa.t_off      = t0;
                fa.t_count    = bt;
                fa.ks         = 1;
                fa.total_rows = tot_rows;
                fa.blk_rows   = blk_rows;
                fa.mode       = 2;
                Q4_LAUNCH(q4g_fitq_fin_entry, dim3((unsigned) n_blocks, (unsigned) bt, 1u),
                          dim3((unsigned) q4k_fitq_fin_nt), q4k_fitq_fin_lds(blk_rows), s, fa);
                q4g_fitq_check_err("fitq_mma_amd_grouped_fin");
            }
            continue;
        }
#endif
        int32_t * part_i32 = bp.take<int32_t>((uint64_t) tot_rows * (uint64_t) N);
        q4a_fitq_dp4a da{};
        da.mm         = a;
        da.xq         = xq;
        da.x_scale    = x_scale;
        da.x_sum      = x_sum;
        da.part_i32   = part_i32;
        da.t_off      = t0;
        da.t_count    = bt;
        da.ks         = 1;
        da.total_rows = tot_rows;
        da.mode       = 2;
        q4g_fitq_launch_dp4a_tc(s, da, 8, (unsigned) n_strips, 1u, (unsigned) bt);

        q4a_fitq_fin fa{};
        fa.mm         = a;
        fa.part_i32   = part_i32;
        fa.x_scale    = x_scale;
        fa.x_sum      = x_sum;
        fa.t_off      = t0;
        fa.t_count    = bt;
        fa.ks         = 1;
        fa.total_rows = tot_rows;
        fa.blk_rows   = blk_rows;
        fa.mode       = 2;
        Q4_LAUNCH(q4g_fitq_fin_entry, dim3((unsigned) n_blocks, (unsigned) bt, 1u), dim3((unsigned) q4k_fitq_fin_nt),
                  q4k_fitq_fin_lds(blk_rows), s, fa);
        q4g_fitq_check_err("fitq_dp4a_grouped_fin");
    }
}

void q4g_fitq_moe_up_fast(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                          const q4_gpu_caps * caps) {
    const bool     mr      = q4a_moe_merged(a);
    const q4_wdesc w0      = mr ? a.gate_up : a.gate;
    const int32_t  K       = a.n_embd;
    const int32_t  nff     = a.n_ff;
    const int32_t  k_il    = a.k_il;
    const bool     shared0 = (w0.fitq_shared_in != 0);
    const bool     shared1 = (!mr && a.up.fitq_shared_in != 0);
    const bool     big_k   = K > q4k_fitq_a8_max_fused_k;
    const int32_t  x_mult  = mr ? (shared0 ? 1 : k_il) : ((!shared0 || !shared1) ? k_il : 1);
    const int32_t  proj_n  = w0.n_out;
    // Cap ks against T_ref = 8 so split-K never varies between T=1 and T=2..8
    const uint64_t act_per_t = (uint64_t) x_mult * (q4g_fitq_align4((uint64_t) (K / 4)) +
                                                    (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    const uint64_t gu_per_t  = (uint64_t) k_il * q4g_fitq_align4((uint64_t) (2 * nff));
    const uint64_t fixed_8   = 8ull * (act_per_t + gu_per_t) + 64ull;
    const uint64_t part_cap8 = scratch_floats > fixed_8 ? (scratch_floats - fixed_8) : 0ull;
    const int32_t  ks        = q4k_fitq_plan_ks(proj_n, k_il, K, caps, part_cap8, 8 * k_il);
    const uint64_t need_1    = act_per_t + gu_per_t + (uint64_t) ks * (uint64_t) k_il * (uint64_t) proj_n;
    if (scratch == nullptr || scratch_floats < need_1 + 64ull) {
        throw q4::error("q4g_fitq_moe_up_fast: insufficient FITQ device scratch");
    }
    int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T,
                                                                            (scratch_floats - 64ull) / need_1));
    if (max_t < 1) {
        max_t = 1;
    }

    auto run_proj = [&](const q4_wdesc & w, bool is_shared, float * y_dst, int32_t t0, int32_t tn,
                        int32_t * xq, float * x_scale, int32_t * x_sum, float * xrot_tmp, int32_t * part_i32) {
        const int32_t rot_in   = w.fitq_rot_in > 1 ? w.fitq_rot_in : 1;
        const int32_t rot_out  = w.fitq_rot_out > 1 ? w.fitq_rot_out : 1;
        const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
        const int32_t n_blocks = w.n_out / blk_rows;
        const int32_t n_strips = w.n_out / 16;
        const int32_t x_rows   = is_shared ? tn : (tn * k_il);
        const int32_t slots    = tn * k_il;

        q4a_fitq_rot_a8 ra{};
        ra.x       = a.cur;
        ra.xq      = xq;
        ra.x_scale = x_scale;
        ra.x_sum   = x_sum;
        ra.fitq    = w.fitq;
        ra.sel     = a.sel;
        ra.K       = K;
        ra.ldx     = a.ldx;
        ra.T       = tn;
        ra.t0      = t0;
        ra.k0      = 0;
        ra.k_il    = k_il;
        ra.lsel    = a.lsel;
        ra.mode    = is_shared ? 0 : 1;
        q4g_fitq_run_rot_a8(s, ra, rot_in, x_rows, (unsigned) x_rows, xrot_tmp, caps);

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (rot_out == 128 && (w.n_out & 127) == 0 && (K & 15) == 0) {
            const int32_t eff_cu       = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 1;
            const size_t  hip_smem_lim = q4g_fitq_amd_smem_lim(caps);
            const int32_t n_slabs      = w.n_out / 128;
            if (n_slabs * slots >= eff_cu && hip_smem_lim >= q4k_fitq_amd_dec512_lds(1)) {
                q4a_fitq_amd_dec ha{};
                ha.w        = w;
                ha.xq       = xq;
                ha.x_scale  = x_scale;
                ha.x_sum    = x_sum;
                ha.sel      = a.sel;
                ha.y_moe    = y_dst;
                ha.ldy_moe  = 2 * nff;
                ha.t_off    = t0;
                ha.t_count  = tn;
                ha.k_il     = k_il;
                ha.lsel     = a.lsel;
                ha.ks       = 1;
                ha.tc_cap   = 1;
                ha.mode     = 1;
                ha.shared_x = is_shared ? 1 : 0;
                q4g_fitq_amd_launch_dec512(s, ha, 1, (unsigned) n_slabs, (unsigned) slots);
                return;
            }
            if (hip_smem_lim >= q4k_fitq_amd_dec_lds(1)) {
                q4g_fitq_bump sk_bp{reinterpret_cast<float *>(part_i32),
                                    (uint64_t) ks * (uint64_t) slots * (uint64_t) proj_n, 0};
                int32_t *     acc_sk = nullptr;
                uint32_t *    cnt_sk = nullptr;
                const int32_t ks_amd =
                    q4g_fitq_amd_prepare_splitk(s, w.n_out, slots, K, 1, 1, caps, sk_bp, acc_sk, cnt_sk);
                q4a_fitq_amd_dec ha{};
                ha.w        = w;
                ha.xq       = xq;
                ha.x_scale  = x_scale;
                ha.x_sum    = x_sum;
                ha.acc_i32  = acc_sk;
                ha.done_cnt = cnt_sk;
                ha.sel      = a.sel;
                ha.y_moe    = y_dst;
                ha.ldy_moe  = 2 * nff;
                ha.t_off    = t0;
                ha.t_count  = tn;
                ha.k_il     = k_il;
                ha.lsel     = a.lsel;
                ha.ks       = ks_amd;
                ha.tc_cap   = 1;
                ha.mode     = 1;
                ha.shared_x = is_shared ? 1 : 0;
                q4g_fitq_amd_launch_slab128(s, ha, 1, (unsigned) n_slabs, (unsigned) ks_amd, (unsigned) slots);
                return;
            }
        }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if ((rot_out <= 1 || rot_out == 128) && (w.n_out & 127) == 0 && (K & 15) == 0) {
            const int32_t n_slabs = w.n_out / 128;
            const auto    sk      = q4g_fitq_cu_get_splitk();
            const int32_t max_sl  = sk.acc_i32 != nullptr ? q4g_fitq_cu_splitk_buf::max_slabs : 0;
            const int32_t ks_cu   = q4k_fitq_cu_plan_ks(w.n_out, slots, K, caps, max_sl);
            q4a_fitq_cu_dec ca{};
            ca.w        = w;
            ca.xq       = xq;
            ca.x_scale  = x_scale;
            ca.x_sum    = x_sum;
            ca.sel      = a.sel;
            ca.y_moe    = y_dst;
            ca.acc_i32  = sk.acc_i32;
            ca.done_cnt = sk.done_cnt;
            ca.ldy_moe  = 2 * nff;
            ca.t_off    = t0;
            ca.t_count  = tn;
            ca.k_il     = k_il;
            ca.lsel     = a.lsel;
            ca.ks       = ks_cu;
            ca.mode     = 1;
            ca.shared_x = is_shared ? 1 : 0;
            q4g_fitq_cu_launch_slab128(s, ca, 1, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) slots);
            return;
        }
#endif

        const bool use_blk128 = q4k_fitq_use_blk128(w.n_out, slots, ks, rot_out, caps);

        q4a_fitq_dp4a da{};
        da.w          = w;
        da.xq         = xq;
        da.x_scale    = x_scale;
        da.x_sum      = x_sum;
        da.part_i32   = use_blk128 ? nullptr : part_i32;
        da.sel        = a.sel;
        da.t_off      = t0;
        da.t_count    = tn;
        da.k_il       = k_il;
        da.lsel       = a.lsel;
        da.ks         = ks;
        da.total_rows = slots;
        da.mode       = 1;
        da.shared_x   = is_shared ? 1 : 0;
        da.y_moe      = y_dst;
        da.ldy_moe    = 2 * nff;
        if (use_blk128) {
            q4g_fitq_launch_dp4a_blk128_tc(s, da, 1, (unsigned) n_blocks, (unsigned) slots);
            return;
        }
        q4g_fitq_launch_dp4a_tc(s, da, 1, (unsigned) n_strips, (unsigned) ks, (unsigned) slots);

        q4a_fitq_fin fa{};
        fa.w          = w;
        fa.y          = y_dst;
        fa.part_i32   = part_i32;
        fa.x_scale    = x_scale;
        fa.x_sum      = x_sum;
        fa.sel        = a.sel;
        fa.t_off      = t0;
        fa.t_count    = tn;
        fa.k_il       = k_il;
        fa.lsel       = a.lsel;
        fa.ldy        = 2 * nff;
        fa.ks         = ks;
        fa.total_rows = slots;
        fa.blk_rows   = blk_rows;
        fa.mode       = 1;
        fa.shared_x   = is_shared ? 1 : 0;
        Q4_LAUNCH(q4g_fitq_fin_entry, dim3((unsigned) n_blocks, (unsigned) slots, 1u), dim3((unsigned) q4k_fitq_fin_nt),
                  q4k_fitq_fin_lds(blk_rows), s, fa);
        q4g_fitq_check_err("fitq_moe_up_fin");
    };

    const dim3 nt((unsigned) q4k_fitq_nt);
    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn    = std::min(max_t, a.T - t0);
        const int32_t slots = tn * k_il;
        q4g_fitq_bump bp{scratch, scratch_floats, 0};
        int32_t *     xq       = bp.take<int32_t>((uint64_t) (tn * x_mult) * (uint64_t) (K / 4));
        float *       x_scale  = bp.take<float>((uint64_t) (tn * x_mult));
        int32_t *     x_sum    = bp.take<int32_t>((uint64_t) (tn * x_mult));
        float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) (tn * x_mult) * (uint64_t) K) : nullptr;
        float *       gu_tmp   = bp.take<float>((uint64_t) slots * (uint64_t) (2 * nff));
        int32_t *     part_i32 = bp.take<int32_t>((uint64_t) ks * (uint64_t) slots * (uint64_t) proj_n);

        if (mr) {
            run_proj(a.gate_up, shared0, gu_tmp, t0, tn, xq, x_scale, x_sum, xrot_tmp, part_i32);
        } else {
            run_proj(a.gate, shared0, gu_tmp, t0, tn, xq, x_scale, x_sum, xrot_tmp, part_i32);
            run_proj(a.up, shared1, gu_tmp + nff, t0, tn, xq, x_scale, x_sum, xrot_tmp, part_i32);
        }

        q4a_fitq_moe_post pa{};
        pa.src     = gu_tmp;
        pa.dst     = a.act;
        pa.experts = w0.experts;
        pa.sel     = a.sel;
        pa.t0      = t0;
        pa.t_chunk = tn;
        pa.k0      = a.k0;
        pa.k_il    = k_il;
        pa.lsel    = a.lsel;
        pa.ldsrc   = 2 * nff;
        pa.lddst   = a.lda;
        pa.n       = nff;
        const unsigned sgx = (unsigned) ((nff + q4k_fitq_nt - 1) / q4k_fitq_nt);
        Q4_LAUNCH(q4g_fitq_moe_swiglu_entry, dim3(sgx, (unsigned) slots, 1u), nt, 0, s, pa);
        q4g_fitq_check_err("fitq_moe_swiglu_fast");
    }
}

void q4g_fitq_moe_down_fast(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                            const q4_gpu_caps * caps) {
    const int32_t  K        = a.n_ff;
    const int32_t  E        = a.n_embd;
    const int32_t  k_il     = a.k_il;
    const int32_t  rot_in   = a.down.fitq_rot_in > 1 ? a.down.fitq_rot_in : 1;
    const int32_t  rot_out  = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    const int32_t  blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t  n_blocks = E / blk_rows;
    const int32_t  n_strips = E / 16;
    const bool     big_k    = K > q4k_fitq_a8_max_fused_k;
    const uint64_t act_per_t = (uint64_t) k_il * (q4g_fitq_align4((uint64_t) (K / 4)) +
                                                  (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    const uint64_t dn_per_t  = (uint64_t) k_il * q4g_fitq_align4((uint64_t) E);
    const uint64_t fixed_8   = 8ull * (act_per_t + dn_per_t) + 64ull;
    const uint64_t part_cap8 = scratch_floats > fixed_8 ? (scratch_floats - fixed_8) : 0ull;
    const int32_t  ks        = q4k_fitq_plan_ks(E, k_il, K, caps, part_cap8, 8 * k_il);
    const uint64_t need_1    = act_per_t + dn_per_t + (uint64_t) ks * (uint64_t) k_il * (uint64_t) E;
    if (scratch == nullptr || scratch_floats < need_1 + 64ull) {
        throw q4::error("q4g_fitq_moe_down_fast: insufficient FITQ device scratch");
    }
    int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T,
                                                                            (scratch_floats - 64ull) / need_1));
    if (max_t < 1) {
        max_t = 1;
    }

    const dim3 nt((unsigned) q4k_fitq_nt);
    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn    = std::min(max_t, a.T - t0);
        const int32_t slots = tn * k_il;
        q4g_fitq_bump bp{scratch, scratch_floats, 0};
        int32_t *     xq       = bp.take<int32_t>((uint64_t) slots * (uint64_t) (K / 4));
        float *       x_scale  = bp.take<float>((uint64_t) slots);
        int32_t *     x_sum    = bp.take<int32_t>((uint64_t) slots);
        float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) slots * (uint64_t) K) : nullptr;
        float *       down_tmp = bp.take<float>((uint64_t) slots * (uint64_t) E);
        int32_t *     part_i32 = bp.take<int32_t>((uint64_t) ks * (uint64_t) slots * (uint64_t) E);

        q4a_fitq_rot_a8 ra{};
        ra.x       = a.act;
        ra.xq      = xq;
        ra.x_scale = x_scale;
        ra.x_sum   = x_sum;
        ra.fitq    = a.down.fitq;
        ra.sel     = a.sel;
        ra.K       = K;
        ra.ldx     = a.lda;
        ra.T       = tn;
        ra.t0      = t0;
        ra.k0      = a.k0;
        ra.k_il    = k_il;
        ra.lsel    = a.lsel;
        ra.mode    = 1;
        q4g_fitq_run_rot_a8(s, ra, rot_in, slots, (unsigned) slots, xrot_tmp, caps);

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        bool hip_done = false;
        if (rot_out == 128 && (E & 127) == 0 && (K & 15) == 0) {
            const int32_t eff_cu       = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 1;
            const size_t  hip_smem_lim = q4g_fitq_amd_smem_lim(caps);
            const int32_t n_slabs      = E / 128;
            if (n_slabs * slots >= eff_cu && hip_smem_lim >= q4k_fitq_amd_dec512_lds(1)) {
                q4a_fitq_amd_dec ha{};
                ha.w        = a.down;
                ha.xq       = xq;
                ha.x_scale  = x_scale;
                ha.x_sum    = x_sum;
                ha.sel      = a.sel;
                ha.y_moe    = down_tmp;
                ha.ldy_moe  = E;
                ha.t_off    = t0;
                ha.t_count  = tn;
                ha.k_il     = k_il;
                ha.lsel     = a.lsel;
                ha.ks       = 1;
                ha.tc_cap   = 1;
                ha.mode     = 1;
                ha.shared_x = 0;
                q4g_fitq_amd_launch_dec512(s, ha, 1, (unsigned) n_slabs, (unsigned) slots);
                hip_done = true;
            } else if (hip_smem_lim >= q4k_fitq_amd_dec_lds(1)) {
                q4g_fitq_bump sk_bp{reinterpret_cast<float *>(part_i32),
                                    (uint64_t) ks * (uint64_t) slots * (uint64_t) E, 0};
                int32_t *     acc_sk = nullptr;
                uint32_t *    cnt_sk = nullptr;
                const int32_t ks_amd =
                    q4g_fitq_amd_prepare_splitk(s, E, slots, K, 1, 1, caps, sk_bp, acc_sk, cnt_sk);
                q4a_fitq_amd_dec ha{};
                ha.w        = a.down;
                ha.xq       = xq;
                ha.x_scale  = x_scale;
                ha.x_sum    = x_sum;
                ha.acc_i32  = acc_sk;
                ha.done_cnt = cnt_sk;
                ha.sel      = a.sel;
                ha.y_moe    = down_tmp;
                ha.ldy_moe  = E;
                ha.t_off    = t0;
                ha.t_count  = tn;
                ha.k_il     = k_il;
                ha.lsel     = a.lsel;
                ha.ks       = ks_amd;
                ha.tc_cap   = 1;
                ha.mode     = 1;
                ha.shared_x = 0;
                q4g_fitq_amd_launch_slab128(s, ha, 1, (unsigned) n_slabs, (unsigned) ks_amd, (unsigned) slots);
                hip_done = true;
            }
        }
        if (!hip_done)
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if ((rot_out <= 1 || rot_out == 128) && (E & 127) == 0 && (K & 15) == 0) {
            const int32_t n_slabs = E / 128;
            const auto    sk      = q4g_fitq_cu_get_splitk();
            const int32_t max_sl  = sk.acc_i32 != nullptr ? q4g_fitq_cu_splitk_buf::max_slabs : 0;
            const int32_t ks_cu   = q4k_fitq_cu_plan_ks(E, slots, K, caps, max_sl);
            q4a_fitq_cu_dec ca{};
            ca.w        = a.down;
            ca.xq       = xq;
            ca.x_scale  = x_scale;
            ca.x_sum    = x_sum;
            ca.sel      = a.sel;
            ca.y_moe    = down_tmp;
            ca.acc_i32  = sk.acc_i32;
            ca.done_cnt = sk.done_cnt;
            ca.ldy_moe  = E;
            ca.t_off    = t0;
            ca.t_count  = tn;
            ca.k_il     = k_il;
            ca.lsel     = a.lsel;
            ca.ks       = ks_cu;
            ca.mode     = 1;
            ca.shared_x = 0;
            q4g_fitq_cu_launch_slab128(s, ca, 1, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) slots);
        } else
#endif
        {
            const bool use_blk128 = q4k_fitq_use_blk128(E, slots, ks, rot_out, caps);

            q4a_fitq_dp4a da{};
            da.w          = a.down;
            da.xq         = xq;
            da.x_scale    = x_scale;
            da.x_sum      = x_sum;
            da.part_i32   = use_blk128 ? nullptr : part_i32;
            da.sel        = a.sel;
            da.t_off      = t0;
            da.t_count    = tn;
            da.k_il       = k_il;
            da.lsel       = a.lsel;
            da.ks         = ks;
            da.total_rows = slots;
            da.mode       = 1;
            da.shared_x   = 0;
            da.y_moe      = down_tmp;
            da.ldy_moe    = E;
            if (use_blk128) {
                q4g_fitq_launch_dp4a_blk128_tc(s, da, 1, (unsigned) n_blocks, (unsigned) slots);
            } else {
                q4g_fitq_launch_dp4a_tc(s, da, 1, (unsigned) n_strips, (unsigned) ks, (unsigned) slots);

                q4a_fitq_fin fa{};
                fa.w          = a.down;
                fa.y          = down_tmp;
                fa.part_i32   = part_i32;
                fa.x_scale    = x_scale;
                fa.x_sum      = x_sum;
                fa.sel        = a.sel;
                fa.t_off      = t0;
                fa.t_count    = tn;
                fa.k_il       = k_il;
                fa.lsel       = a.lsel;
                fa.ldy        = E;
                fa.ks         = ks;
                fa.total_rows = slots;
                fa.blk_rows   = blk_rows;
                fa.mode       = 1;
                fa.shared_x   = 0;
                Q4_LAUNCH(q4g_fitq_fin_entry, dim3((unsigned) n_blocks, (unsigned) slots, 1u), dim3((unsigned) q4k_fitq_fin_nt),
                          q4k_fitq_fin_lds(blk_rows), s, fa);
                q4g_fitq_check_err("fitq_moe_down_fin");
            }
        }

        q4a_fitq_moe_post pa{};
        pa.src     = down_tmp;
        pa.lane    = a.lane;
        pa.sh      = a.sh;
        pa.wts     = a.wts;
        pa.dst     = a.out;
        pa.experts = a.down.experts;
        pa.sel     = a.sel;
        pa.t0      = t0;
        pa.t_chunk = tn;
        pa.k0      = a.k0;
        pa.k_il    = k_il;
        pa.lsel    = a.lsel;
        pa.lwt     = a.lwt;
        pa.ldsrc   = E;
        pa.ldlane  = a.ldlane;
        pa.ldh     = a.ldh;
        pa.lddst   = a.ldo;
        pa.n       = E;
        const unsigned cgx = (unsigned) ((E + q4k_fitq_nt - 1) / q4k_fitq_nt);
        Q4_LAUNCH(q4g_fitq_moe_down_comb_entry, dim3(cgx, (unsigned) tn, 1u), nt, 0, s, pa);
        q4g_fitq_check_err("fitq_moe_down_comb_fast");
    }
}

}  // namespace

void q4g_fitq_mm(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats, const q4_gpu_caps * caps,
                 bool fast) {
    q4g_fitq_check_w(a.w, "q4g_fitq_mm");
    if (a.T <= 0 || a.w.n_out <= 0) {
        return;
    }
    if (fast) {
        q4g_fitq_mm_fast(s, a, scratch, scratch_floats, caps);
        return;
    }
    const int32_t K        = a.w.n_in;
    const int32_t N        = a.w.n_out;
    const int32_t rot_in   = a.w.fitq_rot_in > 1 ? a.w.fitq_rot_in : 1;
    const int32_t rot_out  = a.w.fitq_rot_out > 1 ? a.w.fitq_rot_out : 1;
    const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t n_blocks = N / blk_rows;
    const int32_t rot_by   = rot_in > 1 ? (K / rot_in) : ((K + q4k_fitq_nt - 1) / q4k_fitq_nt);
    const size_t  rot_lds  = q4k_fitq_rot_lds(rot_in);
    const dim3    nt((unsigned) q4k_fitq_nt);

    if (a.tiles == nullptr) {
        if (scratch == nullptr || scratch_floats < (uint64_t) K) {
            throw q4::error("q4g_fitq_mm: insufficient FITQ device scratch");
        }
        const int32_t max_t = (int32_t) std::min<uint64_t>((uint64_t) a.T, scratch_floats / (uint64_t) K);
        for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
            const int32_t tn = std::min(max_t, a.T - t0);
            const int32_t tc = q4k_fitq_pick_tc(n_blocks, tn, blk_rows, caps);

            q4a_fitq_rot ra{};
            ra.x      = a.x;
            ra.y      = scratch;
            ra.fitq   = a.w.fitq;
            ra.cols   = a.cols;
            ra.K      = K;
            ra.ldx    = a.ldx;
            ra.T      = tn;
            ra.t0     = t0;
            ra.rot_in = rot_in;
            ra.mode   = 0;
            Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3((unsigned) tn, (unsigned) rot_by, 1u), nt, rot_lds, s, ra);
            q4g_fitq_check_err("fitq_rot_in");

            q4a_fitq_mm ma{};
            ma.mm       = a;
            ma.xrot     = scratch;
            ma.t_off    = t0;
            ma.t_count  = tn;
            ma.blk_rows = blk_rows;
            ma.grouped  = 0;
            const unsigned gy = (unsigned) ((tn + tc - 1) / tc);
            q4g_fitq_launch_mm_tc(s, ma, tc, (unsigned) n_blocks, gy, q4k_fitq_mm_lds(tc, blk_rows));
        }
        return;
    }

    // Grouped MoE prefill (tiles)
    if (a.n_tiles <= 0) {
        return;
    }
    const uint64_t tile_floats = 64ull * (uint64_t) K;
    if (scratch == nullptr || scratch_floats < tile_floats) {
        throw q4::error("q4g_fitq_mm: insufficient FITQ device scratch for grouped prefill");
    }
    const int32_t max_bt = (int32_t) std::min<uint64_t>((uint64_t) a.n_tiles, scratch_floats / tile_floats);
    const int32_t tc     = q4k_fitq_pick_tc(n_blocks, 8, blk_rows, caps);
    const size_t  mm_lds = q4k_fitq_mm_lds(tc, blk_rows);

    for (int32_t t0 = 0; t0 < a.n_tiles; t0 += max_bt) {
        const int32_t bt = std::min(max_bt, a.n_tiles - t0);

        q4a_fitq_rot ra{};
        ra.x      = a.x;
        ra.y      = scratch;
        ra.fitq   = a.w.fitq;
        ra.cols   = a.cols;
        ra.tiles  = a.tiles;
        ra.K      = K;
        ra.ldx    = a.ldx;
        ra.T      = bt;
        ra.t0     = t0;
        ra.rot_in = rot_in;
        ra.mode   = 2;
        Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3((unsigned) bt, (unsigned) rot_by, 1u), nt, rot_lds, s, ra);
        q4g_fitq_check_err("fitq_rot_in_grouped");

        q4a_fitq_mm ma{};
        ma.mm       = a;
        ma.xrot     = scratch;
        ma.t_off    = t0;
        ma.t_count  = bt;
        ma.blk_rows = blk_rows;
        ma.grouped  = 1;
        q4g_fitq_launch_mm_tc(s, ma, tc, (unsigned) n_blocks, (unsigned) bt, mm_lds);
    }
}

void q4g_fitq_moe_up(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                     const q4_gpu_caps * caps, bool fast) {
    if (a.T <= 0 || a.k_il <= 0 || a.n_ff <= 0) {
        return;
    }
    const bool     mr = q4a_moe_merged(a);
    const q4_wdesc w0 = mr ? a.gate_up : a.gate;
    q4g_fitq_check_w(w0, "q4g_fitq_moe_up");
    if (!mr) {
        q4g_fitq_check_w(a.up, "q4g_fitq_moe_up(up)");
    }
    if (fast) {
        q4g_fitq_moe_up_fast(s, a, scratch, scratch_floats, caps);
        return;
    }
    (void) caps;
    const int32_t  K        = a.n_embd;
    const int32_t  nff      = a.n_ff;
    const int32_t  k_il     = a.k_il;
    const bool     shared0  = (w0.fitq_shared_in != 0);
    const bool     shared1  = (!mr && a.up.fitq_shared_in != 0);
    const uint64_t x_per_t  = (uint64_t) (mr ? (shared0 ? 1 : k_il) : ((!shared0 || !shared1) ? k_il : 1)) * (uint64_t) K;
    const uint64_t gu_per_t = (uint64_t) k_il * (uint64_t) (2 * nff);
    const uint64_t need_1   = x_per_t + gu_per_t;
    if (scratch == nullptr || scratch_floats < need_1) {
        throw q4::error("q4g_fitq_moe_up: insufficient FITQ device scratch");
    }
    const int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T, scratch_floats / need_1));
    const dim3    nt((unsigned) q4k_fitq_nt);

    auto run_proj = [&](const q4_wdesc & w, bool is_shared, float * xrot, float * y_dst, int32_t t0, int32_t tn) {
        const int32_t rot_in   = w.fitq_rot_in > 1 ? w.fitq_rot_in : 1;
        const int32_t rot_out  = w.fitq_rot_out > 1 ? w.fitq_rot_out : 1;
        const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
        const int32_t n_blocks = w.n_out / blk_rows;
        const int32_t rot_by   = rot_in > 1 ? (K / rot_in) : ((K + q4k_fitq_nt - 1) / q4k_fitq_nt);

        q4a_fitq_rot ra{};
        ra.x      = a.cur;
        ra.y      = xrot;
        ra.fitq   = w.fitq;
        ra.sel    = a.sel;
        ra.K      = K;
        ra.ldx    = a.ldx;
        ra.T      = tn;
        ra.t0     = t0;
        ra.k0     = 0;
        ra.k_il   = k_il;
        ra.lsel   = a.lsel;
        ra.rot_in = rot_in;
        ra.mode   = is_shared ? 0 : 1;
        const unsigned r_gx = (unsigned) (is_shared ? tn : tn * k_il);
        Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3(r_gx, (unsigned) rot_by, 1u), nt, q4k_fitq_rot_lds(rot_in), s, ra);
        q4g_fitq_check_err("fitq_moe_up_rot");

        q4a_fitq_moe_mat ma{};
        ma.w        = w;
        ma.xrot     = xrot;
        ma.y        = y_dst;
        ma.sel      = a.sel;
        ma.t0       = t0;
        ma.t_chunk  = tn;
        ma.k_il     = k_il;
        ma.lsel     = a.lsel;
        ma.ldy      = 2 * nff;
        ma.blk_rows = blk_rows;
        ma.shared_x = is_shared ? 1 : 0;
        Q4_LAUNCH(q4g_fitq_moe_mat_entry, dim3((unsigned) n_blocks, (unsigned) (tn * k_il), 1u), nt,
                  q4k_fitq_mm_lds(1, blk_rows), s, ma);
        q4g_fitq_check_err("fitq_moe_up_mat");
    };

    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn     = std::min(max_t, a.T - t0);
        float *       xrot   = scratch;
        float *       gu_tmp = scratch + (uint64_t) tn * x_per_t;
        if (mr) {
            run_proj(a.gate_up, shared0, xrot, gu_tmp, t0, tn);
        } else {
            run_proj(a.gate, shared0, xrot, gu_tmp, t0, tn);
            run_proj(a.up, shared1, xrot, gu_tmp + nff, t0, tn);
        }

        q4a_fitq_moe_post pa{};
        pa.src     = gu_tmp;
        pa.dst     = a.act;
        pa.experts = w0.experts;
        pa.sel     = a.sel;
        pa.t0      = t0;
        pa.t_chunk = tn;
        pa.k0      = a.k0;
        pa.k_il    = k_il;
        pa.lsel    = a.lsel;
        pa.ldsrc   = 2 * nff;
        pa.lddst   = a.lda;
        pa.n       = nff;
        const unsigned sgx = (unsigned) ((nff + q4k_fitq_nt - 1) / q4k_fitq_nt);
        Q4_LAUNCH(q4g_fitq_moe_swiglu_entry, dim3(sgx, (unsigned) (tn * k_il), 1u), nt, 0, s, pa);
        q4g_fitq_check_err("fitq_moe_swiglu");
    }
}

void q4g_fitq_moe_down(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                       const q4_gpu_caps * caps, bool fast) {
    if (a.T <= 0 || a.k_il <= 0 || a.n_embd <= 0) {
        return;
    }
    q4g_fitq_check_w(a.down, "q4g_fitq_moe_down");
    if (fast) {
        q4g_fitq_moe_down_fast(s, a, scratch, scratch_floats, caps);
        return;
    }
    (void) caps;
    const int32_t  K        = a.n_ff;
    const int32_t  E        = a.n_embd;
    const int32_t  k_il     = a.k_il;
    const int32_t  rot_in   = a.down.fitq_rot_in > 1 ? a.down.fitq_rot_in : 1;
    const int32_t  rot_out  = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    const int32_t  blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t  n_blocks = E / blk_rows;
    const int32_t  rot_by   = rot_in > 1 ? (K / rot_in) : ((K + q4k_fitq_nt - 1) / q4k_fitq_nt);
    const uint64_t x_per_t  = (uint64_t) k_il * (uint64_t) K;
    const uint64_t d_per_t  = (uint64_t) k_il * (uint64_t) E;
    const uint64_t need_1   = x_per_t + d_per_t;
    if (scratch == nullptr || scratch_floats < need_1) {
        throw q4::error("q4g_fitq_moe_down: insufficient FITQ device scratch");
    }
    const int32_t max_t = (int32_t) std::min<uint64_t>(64ull, std::min<uint64_t>((uint64_t) a.T, scratch_floats / need_1));
    const dim3    nt((unsigned) q4k_fitq_nt);

    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn       = std::min(max_t, a.T - t0);
        float *       xrot     = scratch;
        float *       down_tmp = scratch + (uint64_t) tn * x_per_t;

        q4a_fitq_rot ra{};
        ra.x      = a.act;
        ra.y      = xrot;
        ra.fitq   = a.down.fitq;
        ra.sel    = a.sel;
        ra.K      = K;
        ra.ldx    = a.lda;
        ra.T      = tn;
        ra.t0     = t0;
        ra.k0     = a.k0;
        ra.k_il   = k_il;
        ra.lsel   = a.lsel;
        ra.rot_in = rot_in;
        ra.mode   = 1;
        Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3((unsigned) (tn * k_il), (unsigned) rot_by, 1u), nt,
                  q4k_fitq_rot_lds(rot_in), s, ra);
        q4g_fitq_check_err("fitq_moe_down_rot");

        q4a_fitq_moe_mat ma{};
        ma.w        = a.down;
        ma.xrot     = xrot;
        ma.y        = down_tmp;
        ma.sel      = a.sel;
        ma.t0       = t0;
        ma.t_chunk  = tn;
        ma.k_il     = k_il;
        ma.lsel     = a.lsel;
        ma.ldy      = E;
        ma.blk_rows = blk_rows;
        ma.shared_x = 0;
        Q4_LAUNCH(q4g_fitq_moe_mat_entry, dim3((unsigned) n_blocks, (unsigned) (tn * k_il), 1u), nt,
                  q4k_fitq_mm_lds(1, blk_rows), s, ma);
        q4g_fitq_check_err("fitq_moe_down_mat");

        q4a_fitq_moe_post pa{};
        pa.src     = down_tmp;
        pa.lane    = a.lane;
        pa.sh      = a.sh;
        pa.wts     = a.wts;
        pa.dst     = a.out;
        pa.experts = a.down.experts;
        pa.sel     = a.sel;
        pa.t0      = t0;
        pa.t_chunk = tn;
        pa.k0      = a.k0;
        pa.k_il    = k_il;
        pa.lsel    = a.lsel;
        pa.lwt     = a.lwt;
        pa.ldsrc   = E;
        pa.ldlane  = a.ldlane;
        pa.ldh     = a.ldh;
        pa.lddst   = a.ldo;
        pa.n       = E;
        const unsigned cgx = (unsigned) ((E + q4k_fitq_nt - 1) / q4k_fitq_nt);
        Q4_LAUNCH(q4g_fitq_moe_down_comb_entry, dim3(cgx, (unsigned) tn, 1u), nt, 0, s, pa);
        q4g_fitq_check_err("fitq_moe_down_comb");
    }
}

bool q4g_fitq_moe_pf_up(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                        const q4_gpu_caps * caps) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (!q4g_fitq_has_mma_amd() || a.T <= 0 || a.k0 <= 0 || a.k0 != a.k_il || a.n_tiles <= 0 || !q4a_moe_merged(a) ||
        q4g_fitq_amd_smem_lim(caps) < q4k_fitq_mma_amd_slab128_lds()) {
        return false;
    }
    const q4_wdesc & w = a.gate_up;
    if (w.type != q4::T_FITQ || w.fitq == nullptr || w.fitq_shared_in == 0 || w.fitq_rot_out != 128 ||
        (w.n_out & 127) != 0 || (w.n_in & 63) != 0 || a.bucket == nullptr || a.tiles == nullptr) {
        return false;
    }
    const int32_t  K      = w.n_in;
    const int32_t  N      = w.n_out;
    const int32_t  rot_in = w.fitq_rot_in > 1 ? w.fitq_rot_in : 1;
    const bool     big_k  = (K > q4k_fitq_a8_max_fused_k);
    const uint64_t need =
        (uint64_t) a.T * (q4g_fitq_align4((uint64_t) (K / 4)) + (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull) +
        64ull;
    if (scratch == nullptr || scratch_floats < need) {
        return false;
    }
    q4g_fitq_bump bp{scratch, scratch_floats, 0};
    int32_t *     xq       = bp.take<int32_t>((uint64_t) a.T * (uint64_t) (K / 4));
    float *       x_scale  = bp.take<float>((uint64_t) a.T);
    int32_t *     x_sum    = bp.take<int32_t>((uint64_t) a.T);
    float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) a.T * (uint64_t) K) : nullptr;

    q4a_fitq_rot_a8 ra{};
    ra.x       = a.cur;
    ra.xq      = xq;
    ra.x_scale = x_scale;
    ra.x_sum   = x_sum;
    ra.fitq    = w.fitq;
    ra.K       = K;
    ra.ldx     = a.ldx;
    ra.T       = a.T;
    ra.t0      = 0;
    ra.mode    = 0;
    q4g_fitq_run_rot_a8(s, ra, rot_in, a.T, (unsigned) a.T, xrot_tmp, caps);

    q4a_mm mm{};
    mm.w       = w;
    mm.x       = a.cur;
    mm.ldx     = a.ldx;
    mm.y       = a.act;
    mm.ldy     = a.lda;
    mm.T       = a.T * a.k_il;
    mm.cols    = a.bucket;
    mm.tiles   = a.tiles;
    mm.n_tiles = a.n_tiles;

    q4a_fitq_mma_amd ha{};
    ha.mm           = mm;
    ha.xq           = xq;
    ha.x_scale      = x_scale;
    ha.x_sum        = x_sum;
    ha.t_off        = 0;
    ha.t_count      = a.n_tiles;
    ha.grouped      = 1;
    ha.direct_out   = 1;
    ha.shared_x_div = a.k0;
    const int32_t n_m = N / 128;
    Q4_LAUNCH(q4g_fitq_mma_amd_slab128_entry, dim3((unsigned) n_m, (unsigned) a.n_tiles, 1u),
              dim3((unsigned) q4k_fitq_amd_nt), q4k_fitq_mma_amd_slab128_lds(), s, ha);
    q4g_fitq_check_err("fitq_mma_amd_moe_pf_up");
    return true;
#else
    (void) s;
    (void) a;
    (void) scratch;
    (void) scratch_floats;
    (void) caps;
    return false;
#endif
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
void q4g_fitq_amd_set_sk(int32_t * acc_i32, uint32_t * done_cnt, int32_t max_slabs, int32_t max_tc,
                         int32_t ** prev_acc, uint32_t ** prev_cnt, int32_t * prev_slabs, int32_t * prev_tc) {
    if (prev_acc != nullptr) {
        *prev_acc = g_q4g_fitq_amd_sk.acc_i32;
    }
    if (prev_cnt != nullptr) {
        *prev_cnt = g_q4g_fitq_amd_sk.done_cnt;
    }
    if (prev_slabs != nullptr) {
        *prev_slabs = g_q4g_fitq_amd_sk.max_slabs;
    }
    if (prev_tc != nullptr) {
        *prev_tc = g_q4g_fitq_amd_sk.max_tc;
    }
    g_q4g_fitq_amd_sk = {acc_i32, done_cnt, max_slabs, max_tc};
}
#endif

void q4g_fitq_check() {
    q4g_check_kernel(&q4g_fitq_rot_in_entry, q4k_fitq_nt, "q4g_fitq_rot_in");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<1>, q4k_fitq_nt, "q4g_fitq_mm_canon<1>");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<2>, q4k_fitq_nt, "q4g_fitq_mm_canon<2>");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<4>, q4k_fitq_nt, "q4g_fitq_mm_canon<4>");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<8>, q4k_fitq_nt, "q4g_fitq_mm_canon<8>");
    q4g_check_kernel(&q4g_fitq_moe_mat_entry, q4k_fitq_nt, "q4g_fitq_moe_mat");
    q4g_check_kernel(&q4g_fitq_moe_swiglu_entry, q4k_fitq_nt, "q4g_fitq_moe_swiglu");
    q4g_check_kernel(&q4g_fitq_moe_down_comb_entry, q4k_fitq_nt, "q4g_fitq_moe_down_comb");
    q4g_check_kernel(&q4g_fitq_rot_a8_entry, q4k_fitq_nt, "q4g_fitq_rot_a8");
    q4g_check_kernel(&q4g_fitq_rot_a8_w512_entry, q4k_fitq_nt, "q4g_fitq_rot_a8_w512");
    q4g_check_kernel(&q4g_fitq_quant_row_a8_entry, q4k_fitq_nt, "q4g_fitq_quant_row_a8");
    q4g_check_kernel(&q4g_fitq_dp4a_entry<1>, q4k_fitq_dp4a_nt, "q4g_fitq_dp4a<1>");
    q4g_check_kernel(&q4g_fitq_dp4a_entry<2>, q4k_fitq_dp4a_nt, "q4g_fitq_dp4a<2>");
    q4g_check_kernel(&q4g_fitq_dp4a_entry<4>, q4k_fitq_dp4a_nt, "q4g_fitq_dp4a<4>");
    q4g_check_kernel(&q4g_fitq_dp4a_entry<8>, q4k_fitq_dp4a_nt, "q4g_fitq_dp4a<8>");
    q4g_check_kernel(&q4g_fitq_dp4a_blk128_entry<1>, q4k_fitq_dp4a_nt, "q4g_fitq_dp4a_blk128<1>");
    q4g_check_kernel(&q4g_fitq_dp4a_blk128_entry<2>, q4k_fitq_dp4a_nt, "q4g_fitq_dp4a_blk128<2>");
    q4g_check_kernel(&q4g_fitq_dp4a_blk128_entry<4>, q4k_fitq_dp4a_nt, "q4g_fitq_dp4a_blk128<4>");
    q4g_check_kernel(&q4g_fitq_dp4a_blk128_entry<8>, q4k_fitq_dp4a_nt, "q4g_fitq_dp4a_blk128<8>");
    q4g_check_kernel(&q4g_fitq_fin_entry, q4k_fitq_fin_nt, "q4g_fitq_fin");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4g_fitq_cu_slab128_entry<1>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_slab128_1");
    q4g_check_kernel(&q4g_fitq_cu_slab128_entry<2>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_slab128_2");
    q4g_check_kernel(&q4g_fitq_cu_slab128_entry<4>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_slab128_4");
    q4g_check_kernel(&q4g_fitq_cu_slab128_entry<8>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_slab128_8");
    q4g_check_kernel(&q4g_fitq_tc_f16_entry<64, false>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_64_f0");
    q4g_check_kernel(&q4g_fitq_tc_f16_entry<64, true>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_64_f1");
    q4g_check_kernel(&q4g_fitq_tc_f16_entry<72, false>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_72_f0");
    q4g_check_kernel(&q4g_fitq_tc_f16_entry<72, true>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_72_f1");
#endif
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    q4g_check_kernel(&q4g_fitq_amd_deq_w_i8_entry, q4k_fitq_amd_nt, "q4g_fitq_amd_deq_w_i8");
    q4g_check_kernel(&q4g_fitq_mma_amd_entry, q4k_fitq_amd_nt, "q4g_fitq_mma_amd");
    q4g_check_kernel(&q4g_fitq_mma_amd_dense128x128_entry, q4k_fitq_amd_nt, "q4g_fitq_mma_amd_dense128x128");
    q4g_check_kernel(&q4g_fitq_mma_amd_slab128_entry, q4k_fitq_amd_nt, "q4g_fitq_mma_amd_slab128");
    q4g_check_kernel(&q4g_fitq_amd_plain8_rot1_entry<1>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_plain8_rot1<1>");
    q4g_check_kernel(&q4g_fitq_amd_plain8_rot1_entry<2>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_plain8_rot1<2>");
    q4g_check_kernel(&q4g_fitq_amd_plain8_rot1_entry<4>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_plain8_rot1<4>");
    q4g_check_kernel(&q4g_fitq_amd_plain8_rot1_entry<8>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_plain8_rot1<8>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<1>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<1>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<2>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<2>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<4>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<4>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<8>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<8>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_entry<1>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512<1>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_entry<2>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512<2>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_entry<4>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512<4>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_entry<8>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512<8>");
    q4g_check_kernel(&q4g_fitq_amd_rot512_entry, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot512");
    q4g_check_kernel(&q4g_fitq_amd_rot_wide_entry<1024>, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot_wide<1024>");
    q4g_check_kernel(&q4g_fitq_amd_rot_wide_entry<2048>, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot_wide<2048>");
    q4g_check_kernel(&q4g_fitq_amd_rot_wide_entry<4096>, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot_wide<4096>");
    q4g_check_kernel(&q4g_fitq_amd_rot_wide_entry<8192>, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot_wide<8192>");
#endif
}
