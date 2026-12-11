// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Project Maya - qwen4moe
//
// gpu/q4g_fitq.cu - CUDA, HIP, and CPU-emulation launchers for FITQ 1.0 kernels:
//   - Canonical exact FP32 (--repeatable): gpu/q4k_fitq_canon.h
//   - Fast A8 dp4a decode/verify & fallback GEMM: gpu/q4k_fitq_rot_a8.h, gpu/q4k_fitq_dp4a.h
//   - Fast CUDA FP16 Tensor Core prefill (caps->has_tc_f16): gpu/q4k_fitq_tc_f16.h
//   - Fast AMD HIP INT8 WMMA/MFMA prefill (RDNA3/3.5/4, CDNA2/3/4, dp4a fallback): gpu/q4k_fitq_mma_amd.h
// Never uses Q4_WARP; sizes grids, split-K, and L2 swizzle from q4_gpu_caps.

#include "../q4_fitq_scratch.h"
#include "q4g_ctx.h"
#include "q4k_fitq_amd_dec.h"
#include "q4k_fitq_amd_rot.h"
#include "q4k_fitq_canon.h"
#include "q4k_fitq_cu_dec.h"
#include "q4k_fitq_dp4a.h"
#include "q4k_fitq_imma.h"
#include "q4k_fitq_imma_check.h"
#include "q4k_fitq_mma_amd.h"
#include "q4k_fitq_moe_grp.h"
#include "q4g_p4.h"
#include "q4k_fitq_p4_gemm.h"
#include "q4k_fitq_rot_a8.h"
#include "q4k_fitq_tc_f16.h"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <string>

namespace {

// ----------------------------------------------------------------------------------------------------------------
// Canonical (--repeatable) entry points

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_rot_in_entry(const q4a_fitq_rot a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_in<q4k_fitq_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_fwht_stage_entry(const q4a_fitq_fwht_stage a) {
    q4k_fitq_fwht_stage_global<q4k_fitq_nt>(q4_item(), a);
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
// Fast A8 dp4a + CUDA FP16 TC entry points

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_rot_a8_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_a8<q4k_fitq_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_rot_a8_w512_entry(const q4a_fitq_rot_a8 a) {
    q4k_fitq_rot_a8_w512<q4k_fitq_nt, false>(q4_item(), nullptr, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_nt) q4g_fitq_rot_a8_w512_swiglu_bf16_entry(const q4a_fitq_rot_a8 a) {
    q4k_fitq_rot_a8_w512<q4k_fitq_nt, true>(q4_item(), nullptr, a);
}

__global__ void Q4_LAUNCH_BOUNDS(32) q4g_fitq_rot_a8_w512_1w_entry(const q4a_fitq_rot_a8 a) {
    q4k_fitq_rot_a8_w512_1w<32>(q4_item(), nullptr, a);
}

template <int K_SPEC, int NT_K>
__global__ void Q4_LAUNCH_BOUNDS(NT_K) q4g_fitq_rot_a8_fast_k_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_rot_a8_fast_k<K_SPEC>(q4_item(), lds, a);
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

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_moe_grp_nt) q4g_fitq_moe_grp_entry(const q4a_fitq_moe_grp a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_moe_group_slots<q4k_fitq_moe_grp_nt>(q4_item(), lds, a);
}

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
template <int ROT_K = 0>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_cu_slab_nt, 4) q4g_fitq_cu_slab128_t1_entry(const q4a_fitq_cu_dec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_cu_slab128<q4k_fitq_cu_slab_nt, 1, ROT_K>(q4_item(), lds, a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_cu_slab_nt, TC <= 4 ? 3 : 2)
    q4g_fitq_cu_slab128_entry(const q4a_fitq_cu_dec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_cu_slab128<q4k_fitq_cu_slab_nt, TC, 0>(q4_item(), lds, a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_cu_slab_nt, 4) q4g_fitq_cu_moe_grp_entry(const q4a_fitq_cu_dec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_cu_moe_grp_slab128<q4k_fitq_cu_slab_nt, TC>(q4_item(), lds, a);
}

void q4g_fitq_check_err(const char * what);

int32_t q4g_fitq_cu_pick_rot_k(int32_t K, int32_t rot_in, int64_t total_ctas, int32_t eff_cu,
                               const q4_gpu_caps * caps) {
    // Only K=512 (e.g. MoE down, 16 distinct expert inputs) beats standalone rot_a8_fast_k + cu_slab128:
    // wider K=2048/4096 share 1 input across 128-160 CTAs so single-CTA rot_a8_fast_k is faster.
    if (K != 512 || rot_in != 512) {
        return 0;
    }
    if (total_ctas > (int64_t) eff_cu * 4) {
        return 0;
    }
    const size_t sm_lim = (caps != nullptr && caps->smem_per_block > 0) ? caps->smem_per_block : (size_t) 49152u;
    if (q4k_fitq_cu_slab_lds(1, 512) > sm_lim) {
        return 0;
    }
    return 512;
}

void q4g_fitq_cu_launch_slab128(q4g_stream_t s, const q4a_fitq_cu_dec & arg, int32_t tc, unsigned gx, unsigned gy,
                                unsigned gz, int32_t rot_k = 0) {
    const dim3   nt((unsigned) q4k_fitq_cu_slab_nt);
    const dim3   grid(gx, gy, gz);
    const size_t lds = q4k_fitq_cu_slab_lds(tc, rot_k);
    void (*k)(const q4a_fitq_cu_dec) = nullptr;
    if (rot_k == 512) {
        k = &q4g_fitq_cu_slab128_t1_entry<512>;
    } else {
        switch (tc) {
            case 1: k = &q4g_fitq_cu_slab128_t1_entry<0>; break;
            case 2: k = &q4g_fitq_cu_slab128_entry<2>; break;
            case 4: k = &q4g_fitq_cu_slab128_entry<4>; break;
            default: k = &q4g_fitq_cu_slab128_entry<8>; break;
        }
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_cu_slab128");
}

void q4g_fitq_cu_launch_moe_grp(q4g_stream_t s, const q4a_fitq_cu_dec & arg, unsigned gx, unsigned gy, unsigned gz) {
    const dim3   nt((unsigned) q4k_fitq_cu_slab_nt);
    const dim3   grid(gx, gy, gz);
    const size_t lds = q4k_fitq_cu_moe_grp_lds(2);
    Q4_LAUNCH(q4g_fitq_cu_moe_grp_entry<2>, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_cu_moe_grp");
}

template <int STR, bool FOLD, int BN = 64>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_tc_nt) q4g_fitq_tc_f16_entry(const q4a_fitq_tc_f16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_tc_f16_gemm_impl<q4k_fitq_tc_nt, STR, FOLD, BN>(q4_item(), lds, a);
}

template <bool FOLD, int CODE = -2>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_tc_v70_bn64_nt, 2) q4g_fitq_tc_v70_bn64_entry(const q4a_fitq_tc_f16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_tc_v70_bn64_impl<q4k_fitq_tc_v70_bn64_nt, FOLD, CODE>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_tc_v70_bn128_nt) q4g_fitq_v70_deq_w_entry(const q4a_fitq_v70_deq_w a) {
    q4k_fitq_v70_deq_w_f16_impl<q4k_fitq_tc_v70_bn128_nt>(q4_item(), a);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
#    define Q4_V70_BN128_LB Q4_LAUNCH_BOUNDS(q4k_fitq_tc_v70_bn128_nt, 2)
#else
#    define Q4_V70_BN128_LB Q4_LAUNCH_BOUNDS(q4k_fitq_tc_v70_bn128_nt, 1)
#endif

template <bool FOLD, bool PREDEQ = false>
__global__ void Q4_V70_BN128_LB q4g_fitq_tc_v70_bn128_entry(const q4a_fitq_tc_f16 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_tc_v70_bn128_impl<q4k_fitq_tc_v70_bn128_nt, FOLD, PREDEQ>(q4_item(), lds, a);
}

template <bool FOLD>
void q4g_fitq_launch_tc_v70_bn64_fold(q4g_stream_t s, const q4a_fitq_tc_f16 & ta, dim3 grid) {
    const dim3    nt((unsigned) q4k_fitq_tc_v70_bn64_nt);
    const size_t  lds     = q4k_fitq_tc_v70_bn64_lds();
    const uint8_t mask    = ta.mm.w.fitq_code_mask;
    const int8_t  dom     = ta.mm.w.fitq_dom_code;
    const bool    uniform = (mask != 0u && (mask & (uint8_t) (mask - 1u)) == 0u);
    auto launch_spec = [&](int8_t c) -> bool {
        switch (c) {
            case 4:  Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<FOLD, 4>), grid, nt, lds, s, ta); return true;
            case 5:  Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<FOLD, 5>), grid, nt, lds, s, ta); return true;
            case 3:  Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<FOLD, 3>), grid, nt, lds, s, ta); return true;
            case 2:  Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<FOLD, 2>), grid, nt, lds, s, ta); return true;
            case 6:  Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<FOLD, 6>), grid, nt, lds, s, ta); return true;
            case -1: Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<FOLD, -1>), grid, nt, lds, s, ta); return true;
            default: return false;
        }
    };
    if (uniform && launch_spec(dom)) {
        return;
    }
    // Mixed-code MoE layers: run the dominant code (88-99% of experts) on its zero-spill specialized entry,
    // followed by one minority pass (skip_code = dom) for the remaining experts.
    if (!uniform && (dom == 2 || dom == 3 || dom == 4 || dom == 5) && launch_spec(dom)) {
        q4a_fitq_tc_f16 rem = ta;
        rem.skip_code       = (int32_t) dom;
        Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<FOLD, -2>), grid, nt, lds, s, rem);
        return;
    }
    Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<FOLD, -2>), grid, nt, lds, s, ta);
}

void q4g_fitq_launch_tc_v70_bn64(q4g_stream_t s, const q4a_fitq_tc_f16 & ta, dim3 grid) {
    if (ta.mm.w.n_in <= 1024) {
        q4g_fitq_launch_tc_v70_bn64_fold<false>(s, ta, grid);
    } else {
        q4g_fitq_launch_tc_v70_bn64_fold<true>(s, ta, grid);
    }
}

void q4g_fitq_launch_tc_v70_bn128(q4g_stream_t s, const q4a_fitq_tc_f16 & ta, dim3 grid, bool predeq) {
    const dim3   nt((unsigned) q4k_fitq_tc_v70_bn128_nt);
    const size_t lds = q4k_fitq_tc_v70_bn128_lds();
    void (*k)(const q4a_fitq_tc_f16) = nullptr;
    if (predeq) {
        k = (ta.mm.w.n_in <= 1024) ? &q4g_fitq_tc_v70_bn128_entry<false, true>
                                   : &q4g_fitq_tc_v70_bn128_entry<true, true>;
    } else {
        k = (ta.mm.w.n_in <= 1024) ? &q4g_fitq_tc_v70_bn128_entry<false, false>
                                   : &q4g_fitq_tc_v70_bn128_entry<true, false>;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, ta);
}

bool q4g_fitq_tc_v70_capable_cur() {
    static std::atomic<int8_t> cache[64] = {};
    int                        dev       = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) {
        return false;
    }
    if (dev < 64) {
        const int8_t s = cache[dev].load(std::memory_order_acquire);
        if (s != 0) {
            return s == 2;
        }
    }
    const q4g_device_info di = q4g_query_device(dev);
    // PTX mma.sync.aligned.m8n8k4 requires probed has_hmma884 plus per-entry [70, 75) binary and SMEM fit.
    const bool ok = di.caps.has_hmma884 &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_v70_deq_w_entry, 70, 75, 0) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<false, -2>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<true, -2>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<false, -1>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<true, -1>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<false, 2>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<true, 2>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<false, 3>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<true, 3>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<false, 4>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<true, 4>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<false, 5>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<true, 5>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<false, 6>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn64_entry<true, 6>, 70, 75,
                                                      q4k_fitq_tc_v70_bn64_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn128_entry<false, false>, 70, 75,
                                                      q4k_fitq_tc_v70_bn128_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn128_entry<true, false>, 70, 75,
                                                      q4k_fitq_tc_v70_bn128_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn128_entry<false, true>, 70, 75,
                                                      q4k_fitq_tc_v70_bn128_lds()) &&
                    q4g_cuda_kernel_capable_range_dev(dev, &q4g_fitq_tc_v70_bn128_entry<true, true>, 70, 75,
                                                      q4k_fitq_tc_v70_bn128_lds());
    if (dev < 64) {
        cache[dev].store(ok ? 2 : 1, std::memory_order_release);
    }
    return ok;
}

// Per-device cached capability probe following v1.2.8 q4g_cuda_kernel_capable_dev: checks device CC, entry
// binaryVersion and ptxVersion >= 70, required shared memory, and (for opt-in STR=72) cudaFuncSetAttribute status.
bool q4g_fitq_cu_dec_capable_cur() {
    static std::atomic<int8_t> cache[64] = {};
    int                        dev       = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) {
        return false;
    }
    if (dev < 64) {
        const int8_t s = cache[dev].load(std::memory_order_acquire);
        if (s != 0) {
            return s == 2;
        }
    }
    const bool ok = q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_cu_slab128_t1_entry<0>, 61, q4k_fitq_cu_slab_lds(1)) &&
                    q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_cu_slab128_t1_entry<512>, 61, q4k_fitq_cu_slab_lds(1, 512)) &&
                    q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_cu_slab128_entry<2>, 61, q4k_fitq_cu_slab_lds(2)) &&
                    q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_cu_slab128_entry<4>, 61, q4k_fitq_cu_slab_lds(4)) &&
                    q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_cu_slab128_entry<8>, 61, q4k_fitq_cu_slab_lds(8)) &&
                    q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_cu_moe_grp_entry<2>, 61, q4k_fitq_cu_moe_grp_lds(2));
    if (dev < 64) {
        cache[dev].store(ok ? 2 : 1, std::memory_order_release);
    }
    return ok;
}

bool q4g_fitq_tc_f16_capable_cur() {
    static std::atomic<int8_t> cache[64] = {};
    int                        dev       = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) {
        return false;
    }
    if (dev < 64) {
        const int8_t s = cache[dev].load(std::memory_order_acquire);
        if (s != 0) {
            return s == 2;
        }
    }
    const size_t          lds64 = q4k_fitq_tc_f16_lds_str(64, 64);
    const size_t          lds32 = q4k_fitq_tc_f16_lds_str(64, 32);
    const q4g_device_info di    = q4g_query_device(dev);
    const size_t          sblk  = di.caps.smem_per_block;
    const size_t          avail = di.caps.smem_optin > sblk ? di.caps.smem_optin : sblk;
    bool                  ok    = (avail >= lds64) &&
                                  q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_tc_f16_entry<64, false, 64>, 70, lds64) &&
                                  q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_tc_f16_entry<64, true, 64>, 70, lds64) &&
                                  q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_tc_f16_entry<64, false, 32>, 70, lds32) &&
                                  q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_tc_f16_entry<64, true, 32>, 70, lds32);
    if (ok && lds64 > sblk) {
        const q4g_error_t e0 = Q4G(FuncSetAttribute)(q4g_fitq_tc_f16_entry<64, false, 64>,
                                                     Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) lds64);
        const q4g_error_t e1 = Q4G(FuncSetAttribute)(q4g_fitq_tc_f16_entry<64, true, 64>,
                                                     Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) lds64);
        if (e0 != Q4G(Success) || e1 != Q4G(Success)) {
            (void) Q4G(GetLastError)();
            ok = false;
        }
    }
    if (dev < 64) {
        cache[dev].store(ok ? 2 : 1, std::memory_order_release);
    }
    return ok;
}

bool q4g_fitq_tc_f16_str72_capable_cur() {
    static std::atomic<int8_t> cache[64] = {};
    int                        dev       = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0) {
        return false;
    }
    if (dev < 64) {
        const int8_t s = cache[dev].load(std::memory_order_acquire);
        if (s != 0) {
            return s == 2;
        }
    }
    const size_t          lds72   = q4k_fitq_tc_f16_lds_str(72, 64);
    const size_t          lds72_3 = q4k_fitq_tc_f16_lds_str(72, 32);
    const q4g_device_info di      = q4g_query_device(dev);
    const size_t          s_sm    = di.caps.smem_per_sm;
    bool                  ok      = (s_sm >= lds72) &&
                                    q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_tc_f16_entry<72, false, 64>, 70, lds72) &&
                                    q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_tc_f16_entry<72, true, 64>, 70, lds72) &&
                                    q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_tc_f16_entry<72, false, 32>, 70, lds72_3) &&
                                    q4g_cuda_kernel_capable_dev(dev, &q4g_fitq_tc_f16_entry<72, true, 32>, 70, lds72_3);
    if (ok) {
        const q4g_error_t e0 = Q4G(FuncSetAttribute)(q4g_fitq_tc_f16_entry<72, false, 64>,
                                                     Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) lds72);
        const q4g_error_t e1 = Q4G(FuncSetAttribute)(q4g_fitq_tc_f16_entry<72, true, 64>,
                                                     Q4G(FuncAttributeMaxDynamicSharedMemorySize), (int) lds72);
        if (e0 != Q4G(Success) || e1 != Q4G(Success)) {
            (void) Q4G(GetLastError)();
            ok = false;
        }
    }
    if (dev < 64) {
        cache[dev].store(ok ? 2 : 1, std::memory_order_release);
    }
    return ok;
}

void q4g_fitq_launch_tc_f16(q4g_stream_t s, const q4a_fitq_tc_f16 & ta, dim3 grid, int32_t bn,
                            const q4_gpu_caps * caps) {
    const int32_t want_str = q4k_fitq_tc_plan_str(caps);
    const int32_t str      = (want_str == 72 && q4g_fitq_tc_f16_str72_capable_cur()) ? 72 : 64;
    const size_t  lds      = q4k_fitq_tc_f16_lds_str(str, bn);
    const dim3    nt((unsigned) q4k_fitq_tc_nt);
    void (*k)(const q4a_fitq_tc_f16) = nullptr;
    if (bn == 32) {
        if (str == 72) {
            k = (ta.mm.w.n_in <= 1024) ? &q4g_fitq_tc_f16_entry<72, false, 32> : &q4g_fitq_tc_f16_entry<72, true, 32>;
        } else {
            k = (ta.mm.w.n_in <= 1024) ? &q4g_fitq_tc_f16_entry<64, false, 32> : &q4g_fitq_tc_f16_entry<64, true, 32>;
        }
    } else {
        if (str == 72) {
            k = (ta.mm.w.n_in <= 1024) ? &q4g_fitq_tc_f16_entry<72, false, 64> : &q4g_fitq_tc_f16_entry<72, true, 64>;
        } else {
            k = (ta.mm.w.n_in <= 1024) ? &q4g_fitq_tc_f16_entry<64, false, 64> : &q4g_fitq_tc_f16_entry<64, true, 64>;
        }
    }
    Q4_LAUNCH(k, grid, nt, lds, s, ta);
}
#endif

#if Q4K_FITQ_IMMA_HOST_ENABLED
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_imma_group_nt) q4g_fitq_imma_group_entry(const q4a_fitq_imma_group a) {
    q4k_fitq_imma_group_slots<q4k_fitq_imma_group_nt>(q4_item(), a);
}

template <int TN>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_imma_mv_nt) q4g_fitq_imma_mv_entry(const q4a_fitq_imma_mv a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_imma_mv<q4k_fitq_imma_mv_nt, TN>(q4_item(), lds, a);
}

template <int NT, int BN, bool SHARED_X = false>
__global__ void Q4_LAUNCH_BOUNDS(NT) q4g_fitq_imma_gemm_entry(const q4a_fitq_imma_gemm a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_imma_gemm<NT, BN, SHARED_X>(q4_item(), lds, a);
}

enum class q4g_fitq_imma_mode : int { auto_mode = 0, off = 1, on = 2, force_unchecked = 3 };

// "force_unchecked" (skipping the start-up self-check) is a test hook: only test builds accept it from the env.
constexpr bool q4g_fitq_imma_force_unchecked_default =
#if defined(Q4_GPU_EMU) || defined(Q4_TEST_BUILD)
    true;
#else
    false;
#endif

q4g_fitq_imma_mode q4g_fitq_imma_parse_mode(const char * e,
                                            bool allow_force_unchecked = q4g_fitq_imma_force_unchecked_default) {
    if (e == nullptr || *e == '\0' || std::strcmp(e, "auto") == 0) {
        return q4g_fitq_imma_mode::auto_mode;
    }
    if (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0) {
        return q4g_fitq_imma_mode::off;
    }
    if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0) {
        return q4g_fitq_imma_mode::on;
    }
    if (std::strcmp(e, "force_unchecked") == 0) {
        return allow_force_unchecked ? q4g_fitq_imma_mode::force_unchecked : q4g_fitq_imma_mode::auto_mode;
    }
    return q4g_fitq_imma_mode::auto_mode;
}

q4g_fitq_imma_mode q4g_fitq_imma_env_mode() {
    return q4g_fitq_imma_parse_mode(std::getenv("MAYA_Q4_FITQ_IMMA"));
}

std::atomic<uint64_t> & q4g_fitq_imma_launch_counter() {
    static std::atomic<uint64_t> c{0};
    return c;
}

bool q4g_fitq_imma_hw_capable() {
#    if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    static q4g_cuda_cap_cache cap_group;
    static q4g_cuda_cap_cache cap_mv1;
    static q4g_cuda_cap_cache cap_mv2;
    static q4g_cuda_cap_cache cap_gemm64;
    static q4g_cuda_cap_cache cap_gemm64_sx;
    static q4g_cuda_cap_cache cap_gemm128;
    return cap_group.query(&q4g_fitq_imma_group_entry, 80, 0) &&
           cap_mv1.query(&q4g_fitq_imma_mv_entry<1>, 80, q4k_fitq_imma_mv_lds(1)) &&
           cap_mv2.query(&q4g_fitq_imma_mv_entry<2>, 80, q4k_fitq_imma_mv_lds(2)) &&
           cap_gemm64.query(&q4g_fitq_imma_gemm_entry<128, 64, false>, 80, q4k_fitq_imma_gemm_lds(64)) &&
           cap_gemm64_sx.query(&q4g_fitq_imma_gemm_entry<128, 64, true>, 80, q4k_fitq_imma_gemm_lds(64)) &&
           cap_gemm128.query(&q4g_fitq_imma_gemm_entry<256, 128, false>, 80, q4k_fitq_imma_gemm_lds(128));
#    else
    return true;
#    endif
}

struct q4g_fitq_imma_selfcheck_cache {
    std::mutex          mu;
    std::atomic<int8_t> state[64] = {};  // 0 = unchecked, 1 = failed (fallback), 2 = passed
};

q4g_fitq_imma_selfcheck_cache & q4g_fitq_imma_sc_cache() {
    static q4g_fitq_imma_selfcheck_cache c;
    return c;
}

q4k_imma_chk::imma_chk_status q4g_fitq_imma_run_selfcheck(bool inject_fault = false, bool record_cache = true,
                                                          q4k_imma_chk::imma_selftest_coverage * out_cov = nullptr,
                                                          bool loud_on_fail = false, bool inject_alloc_fail = false) {
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        return q4k_imma_chk::imma_chk_status::mismatch_or_err;
    }
    auto &                      cache = q4g_fitq_imma_sc_cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    if (record_cache && !inject_fault && !inject_alloc_fail && out_cov == nullptr) {
        const int8_t cur = cache.state[dev].load(std::memory_order_acquire);
        if (cur != 0) {
            if (cur != 2 && loud_on_fail) {
                std::fprintf(stderr,
                             "[fitq] MAYA_Q4_FITQ_IMMA=on requested on device %d, but the INT8 IMMA self-check "
                             "previously failed on this device; using shared fallback path\n",
                             dev);
            }
            return cur == 2 ? q4k_imma_chk::imma_chk_status::passed
                            : q4k_imma_chk::imma_chk_status::mismatch_or_err;
        }
    }
    auto lg = [](const q4a_fitq_imma_group & a) -> bool {
        q4g_fitq_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
        Q4_LAUNCH(q4g_fitq_imma_group_entry, dim3(1u, 1u, 1u), dim3((unsigned) q4k_fitq_imma_group_nt), 0, nullptr, a);
        return Q4G(GetLastError)() == Q4G(Success);
    };
    auto lmv = [](const q4a_fitq_imma_mv & a, int32_t tn_tiles, unsigned gx, unsigned gy, unsigned gz) -> bool {
        q4g_fitq_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
        const size_t lds = q4k_fitq_imma_mv_lds(tn_tiles);
        if (tn_tiles == 2) {
            Q4_LAUNCH(q4g_fitq_imma_mv_entry<2>, dim3(gx, gy, gz), dim3((unsigned) q4k_fitq_imma_mv_nt), lds, nullptr, a);
        } else {
            Q4_LAUNCH(q4g_fitq_imma_mv_entry<1>, dim3(gx, gy, gz), dim3((unsigned) q4k_fitq_imma_mv_nt), lds, nullptr, a);
        }
        return Q4G(GetLastError)() == Q4G(Success);
    };
    auto lgm = [](const q4a_fitq_imma_gemm & a, int32_t bn, dim3 grid) -> bool {
        q4g_fitq_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
        const size_t lds = q4k_fitq_imma_gemm_lds(bn);
        if (bn == 128) {
            auto * k = &q4g_fitq_imma_gemm_entry<256, 128, false>;
            Q4_LAUNCH(k, grid, dim3((unsigned) q4k_fitq_imma_gemm128_nt), lds, nullptr, a);
        } else if (a.grouped != 0 && a.k0_div > 0 && a.mm.cols != nullptr) {
            auto * k = &q4g_fitq_imma_gemm_entry<128, 64, true>;
            Q4_LAUNCH(k, grid, dim3((unsigned) q4k_fitq_imma_gemm64_nt), lds, nullptr, a);
        } else {
            auto * k = &q4g_fitq_imma_gemm_entry<128, 64, false>;
            Q4_LAUNCH(k, grid, dim3((unsigned) q4k_fitq_imma_gemm64_nt), lds, nullptr, a);
        }
        return Q4G(GetLastError)() == Q4G(Success);
    };
    std::string                         why;
    const q4k_imma_chk::imma_chk_status st =
        q4k_imma_chk::run_imma_selftest(lg, lmv, lgm, why, inject_fault, out_cov, inject_alloc_fail);
    if (st == q4k_imma_chk::imma_chk_status::alloc_failed) {
        (void) Q4G(GetLastError)();
        // Never cache a temporary VRAM allocation failure for the process; fall back for this load only.
        if (record_cache || loud_on_fail) {
            std::fprintf(stderr,
                         "[fitq] device %d: INT8 IMMA self-check skipped due to temporary memory allocation failure "
                         "(%s); using shared fallback path for this load\n",
                         dev, why.c_str());
        }
        return st;
    }
    if (st != q4k_imma_chk::imma_chk_status::passed) {
        (void) Q4G(GetLastError)();
        if (loud_on_fail) {
            std::fprintf(stderr,
                         "[fitq] MAYA_Q4_FITQ_IMMA=on requested on device %d, but INT8 IMMA self-check failed (%s); "
                         "using shared fallback path\n",
                         dev, why.c_str());
        } else if (record_cache) {
            std::fprintf(stderr, "[fitq] device %d: INT8 IMMA self-check failed (%s); using shared fallback path\n",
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

void q4g_fitq_prepare_imma_mode(q4_gpu_caps * caps, q4g_fitq_imma_mode mode, bool inject_fault = false,
                                bool inject_alloc_fail = false) {
    if (caps == nullptr) {
        return;
    }
    int dev = 0;
    (void) Q4G(GetDevice)(&dev);
    if (mode == q4g_fitq_imma_mode::off) {
        caps->fitq_imma_state = caps->has_sm80_mma ? 3 : 0;
        return;
    }
    const bool hw_ok = caps->has_sm80_mma && q4g_fitq_imma_hw_capable();
    if (!hw_ok) {
        if (mode == q4g_fitq_imma_mode::on || mode == q4g_fitq_imma_mode::force_unchecked) {
            const char * mname = (mode == q4g_fitq_imma_mode::on) ? "on" : "force_unchecked";
            std::fprintf(stderr,
                         "[fitq] MAYA_Q4_FITQ_IMMA=%s requested on device %d, but device capability (cc %d.%d) or "
                         "compiled sm_80+ binary probe is not met; using shared fallback path\n",
                         mname, dev, caps->cc_major, caps->cc_minor);
            caps->fitq_imma_state = 1;
        } else {
            caps->fitq_imma_state = 0;
        }
        return;
    }
    if (mode == q4g_fitq_imma_mode::force_unchecked) {
        std::fprintf(stderr,
                     "[fitq] device %d: MAYA_Q4_FITQ_IMMA=force_unchecked (test-only): skipping INT8 IMMA self-check\n",
                     dev);
        caps->fitq_imma_state = 4;
        return;
    }
    const bool                          loud = (mode == q4g_fitq_imma_mode::on);
    const q4k_imma_chk::imma_chk_status st =
        q4g_fitq_imma_run_selfcheck(inject_fault, /*record_cache=*/!inject_fault, nullptr, loud, inject_alloc_fail);
    caps->fitq_imma_state = (st == q4k_imma_chk::imma_chk_status::passed) ? 2 : 1;
}

bool q4g_fitq_has_imma(q4g_stream_t s, const q4_gpu_caps * caps) {
    if (caps == nullptr || !caps->has_sm80_mma) {
        return false;
    }
    // Fast path: resolved once per device into dev_caps at reserve_fitq() (zero mutex / API overhead per launch).
    if (caps->fitq_imma_state == 2 || caps->fitq_imma_state == 4) {
        return true;
    }
    if (caps->fitq_imma_state == 1 || caps->fitq_imma_state == 3) {
        return false;
    }
    // Slow path for standalone callers (tests) that did not invoke reserve_fitq().
    const q4g_fitq_imma_mode mode = q4g_fitq_imma_env_mode();
    if (mode == q4g_fitq_imma_mode::off || !q4g_fitq_imma_hw_capable()) {
        return false;
    }
    if (mode == q4g_fitq_imma_mode::force_unchecked) {
        return true;
    }
    int dev = 0;
    if (Q4G(GetDevice)(&dev) != Q4G(Success) || dev < 0 || dev >= 64) {
        return false;
    }
    const int8_t cur = q4g_fitq_imma_sc_cache().state[dev].load(std::memory_order_acquire);
    if (cur != 0) {
        return cur == 2;
    }
    // Never run alloc/sync self-check mid-graph capture; fall back safely until checked eagerly.
    Q4G(StreamCaptureStatus) st = Q4G(StreamCaptureStatusNone);
    if (Q4G(StreamIsCapturing)(s, &st) != Q4G(Success) || st != Q4G(StreamCaptureStatusNone)) {
        return false;
    }
    return q4g_fitq_imma_run_selfcheck(false, true, nullptr, mode == q4g_fitq_imma_mode::on) ==
           q4k_imma_chk::imma_chk_status::passed;
}

void q4g_fitq_check_err(const char * what);
void q4g_fitq_check_status(q4g_error_t e, const char * what);

void q4g_fitq_launch_imma_group(q4g_stream_t s, const q4a_fitq_imma_group & arg, const char * what) {
    q4g_fitq_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
    Q4_LAUNCH(q4g_fitq_imma_group_entry, dim3(1u, 1u, 1u), dim3((unsigned) q4k_fitq_imma_group_nt), 0, s, arg);
    q4g_fitq_check_err(what);
}

void q4g_fitq_launch_imma_mv(q4g_stream_t s, const q4a_fitq_imma_mv & arg, int32_t tn_tiles, unsigned gx, unsigned gy,
                             unsigned gz) {
    q4g_fitq_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
    const dim3   nt((unsigned) q4k_fitq_imma_mv_nt);
    const dim3   grid(gx, gy, gz);
    const size_t lds = q4k_fitq_imma_mv_lds(tn_tiles);
    if (tn_tiles == 2) {
        Q4_LAUNCH(q4g_fitq_imma_mv_entry<2>, grid, nt, lds, s, arg);
    } else {
        Q4_LAUNCH(q4g_fitq_imma_mv_entry<1>, grid, nt, lds, s, arg);
    }
    q4g_fitq_check_err("fitq_imma_mv");
}

void q4g_fitq_launch_imma_gemm(q4g_stream_t s, const q4a_fitq_imma_gemm & arg, int32_t bn, dim3 grid) {
    q4g_fitq_imma_launch_counter().fetch_add(1, std::memory_order_relaxed);
    const size_t lds = q4k_fitq_imma_gemm_lds(bn);
    if (bn == 128) {
        auto * k = &q4g_fitq_imma_gemm_entry<256, 128, false>;
        Q4_LAUNCH(k, grid, dim3((unsigned) q4k_fitq_imma_gemm128_nt), lds, s, arg);
    } else if (arg.grouped != 0 && arg.k0_div > 0 && arg.mm.cols != nullptr) {
        auto * k = &q4g_fitq_imma_gemm_entry<128, 64, true>;
        Q4_LAUNCH(k, grid, dim3((unsigned) q4k_fitq_imma_gemm64_nt), lds, s, arg);
    } else {
        auto * k = &q4g_fitq_imma_gemm_entry<128, 64, false>;
        Q4_LAUNCH(k, grid, dim3((unsigned) q4k_fitq_imma_gemm64_nt), lds, s, arg);
    }
    q4g_fitq_check_err("fitq_imma_gemm");
}

// Resolve split-K buffer + planned ks for IMMA mv: prefers the creation-time pre-zeroed self-zeroing split-K
// prefix carved from scratch (zero MemsetAsync per launch); falls back to transient scratch + async memset only
// when tc_max > sk_view.max_tc (TN == 2) or active slabs exceed sk_view.cap_slabs.
int32_t q4g_fitq_imma_prepare_splitk(q4g_stream_t s, int32_t N, int32_t n_slots, int32_t K, int32_t tn_tiles,
                                     const q4_gpu_caps * caps, const q4_fitq_splitk_view & sk_view, int32_t * tmp_i32,
                                     uint64_t tmp_cap_i32, int32_t *& acc_out, uint32_t *& cnt_out) {
    const int32_t  n_slabs = (N + 127) >> 7;
    const int32_t  tc_max  = tn_tiles * 8;
    const uint64_t active  = (uint64_t) n_slabs * (uint64_t) n_slots;
    if (sk_view.acc_i32 != nullptr && sk_view.done_cnt != nullptr && sk_view.max_tc >= tc_max &&
        active <= (uint64_t) sk_view.cap_slabs) {
        const int32_t ks_im = q4k_fitq_imma_plan_ks(N, n_slots, K, tn_tiles, caps, sk_view.cap_slabs);
        if (ks_im > 1) {
            acc_out = sk_view.acc_i32;
            cnt_out = sk_view.done_cnt;
            return ks_im;
        }
        acc_out = nullptr;
        cnt_out = nullptr;
        return 1;
    }
    if (tmp_i32 != nullptr && tmp_cap_i32 > 0ull) {
        const uint64_t per_sl = (uint64_t) tc_max * 128ull + 4ull;
        const int32_t  max_sl = (int32_t) std::min<uint64_t>(tmp_cap_i32 / per_sl, (uint64_t) INT32_MAX);
        const int32_t  ks_im  = q4k_fitq_imma_plan_ks(N, n_slots, K, tn_tiles, caps, max_sl);
        if (ks_im > 1) {
            const uint64_t acc_n = active * (uint64_t) tc_max * 128ull;
            const uint64_t cnt_n = active;
            const uint64_t acc_a = q4_fitq_align4(acc_n);
            if (acc_a + cnt_n <= tmp_cap_i32) {
                acc_out = tmp_i32;
                cnt_out = reinterpret_cast<uint32_t *>(tmp_i32 + acc_a);
                q4g_fitq_check_status(Q4G(MemsetAsync)(acc_out, 0, (size_t) (acc_n * sizeof(int32_t)), s),
                                      "fitq_imma_splitk_zero_acc");
                q4g_fitq_check_status(Q4G(MemsetAsync)(cnt_out, 0, (size_t) (cnt_n * sizeof(uint32_t)), s),
                                      "fitq_imma_splitk_zero_cnt");
                return ks_im;
            }
        }
    }
    acc_out = nullptr;
    cnt_out = nullptr;
    return 1;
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
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_plain8_bp4_full_entry(const q4a_fitq_amd_bp4 a) {
    q4k_fitq_amd_plain8_bp4_full<q4k_fitq_amd_dec_nt, TC>(q4_item(), a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_plain8_bp4_hi4_entry(const q4a_fitq_amd_bp4 a) {
    q4k_fitq_amd_plain8_bp4_hi4<q4k_fitq_amd_dec_nt, TC>(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_bp4_prep_entry(const q4a_fitq_amd_bp4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_bp4_prep(q4_item(), lds, a);
}

template <int TC>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_bp4_stage1_entry(const q4a_fitq_amd_bp4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_bp4_stage1<q4k_fitq_amd_dec_nt, TC>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(64) q4g_fitq_amd_bp4_seed_entry(const q4a_fitq_amd_bp4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_bp4_seed(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_bp4_stage2_entry(const q4a_fitq_amd_bp4 a) {
    q4k_fitq_amd_bp4_stage2(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(32) q4g_fitq_amd_bp4_fin_entry(const q4a_fitq_amd_bp4 a) {
    q4k_fitq_amd_bp4_fin(q4_item(), a);
}

constexpr int q4g_bp4_top_nt = 512;  // Path C's per-share kernels (top_seed1, top_pick): Q4A_ROW_NB of them a row

__global__ void Q4_LAUNCH_BOUNDS(q4g_bp4_top_nt) q4g_fitq_amd_bp4_top_seed1_entry(const q4a_fitq_amd_bp4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_bp4_top_seed1<q4g_bp4_top_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_bp4_top_seed2_entry(const q4a_fitq_amd_bp4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_bp4_top_seed2<q4k_fitq_amd_dec_nt>(q4_item(), lds, a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_bp4_top_stage2_entry(const q4a_fitq_amd_bp4 a) {
    q4k_fitq_amd_bp4_top_stage2(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_bp4_top_fix_entry(const q4a_fitq_amd_bp4 a) {
    q4k_fitq_amd_bp4_top_fix(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4g_bp4_top_nt) q4g_fitq_amd_bp4_top_pick_entry(const q4a_fitq_amd_bp4 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_bp4_top_pick<q4g_bp4_top_nt>(q4_item(), lds, a);
}

template <int TC, int ROT_K = 0, bool SWIGLU_F32 = false>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec_nt) q4g_fitq_amd_slab128_entry(const q4a_fitq_amd_dec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_slab128<q4k_fitq_amd_dec_nt, TC, ROT_K, SWIGLU_F32>(q4_item(), lds, a);
}

template <int TC, int ROT_K = 0>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec512_nt) q4g_fitq_amd_dec512_entry(const q4a_fitq_amd_dec a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_dec512<q4k_fitq_amd_dec512_nt, TC, ROT_K>(q4_item(), lds, a);
}

template <int TC, int ROT_K = 0>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_dec512_nt)
    q4g_fitq_amd_dec512_pair_entry(const q4a_fitq_amd_dec a0, const q4a_fitq_amd_dec a1, int32_t s0) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_dec512_pair<q4k_fitq_amd_dec512_nt, TC, ROT_K>(q4_item(), lds, a0, a1, s0);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_rot_nt) q4g_fitq_amd_rot512_entry(const q4a_fitq_rot_a8 a) {
    q4k_fitq_amd_rot512<q4k_fitq_amd_rot_nt, false, false>(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_rot_nt) q4g_fitq_amd_rot512_swiglu_bf16_entry(const q4a_fitq_rot_a8 a) {
    q4k_fitq_amd_rot512<q4k_fitq_amd_rot_nt, true, false>(q4_item(), a);
}

__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_rot_nt) q4g_fitq_amd_rot512_swiglu_f32_entry(const q4a_fitq_rot_a8 a) {
    q4k_fitq_amd_rot512<q4k_fitq_amd_rot_nt, false, true>(q4_item(), a);
}

template <int K_FIXED>
__global__ void Q4_LAUNCH_BOUNDS(q4k_fitq_amd_rot_nt) q4g_fitq_amd_rot_wide_entry(const q4a_fitq_rot_a8 a) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    q4k_fitq_amd_rot_wide<q4k_fitq_amd_rot_nt, K_FIXED>(q4_item(), lds, a);
}
#endif

// ----------------------------------------------------------------------------------------------------------------
// Helpers

void q4g_fitq_check_status(q4g_error_t e, const char * what) {
    if (e != Q4G(Success)) {
        throw q4::error(std::string("GPU backend: ") + what + " (FITQ) failed: " + Q4G(GetErrorString)(e));
    }
}

void q4g_fitq_check_err(const char * what) {
    q4g_fitq_check_status(Q4G(GetLastError)(), what);
}

#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
void q4g_fitq_launch_moe_grp(q4g_stream_t s, const q4a_fitq_moe_grp & arg, const char * what) {
    Q4_LAUNCH(q4g_fitq_moe_grp_entry, dim3(1u, 1u, 1u), dim3((unsigned) q4k_fitq_moe_grp_nt),
              q4k_fitq_moe_grp_lds(), s, arg);
    q4g_fitq_check_err(what);
}
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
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

void q4g_fitq_amd_launch_bp4_full(q4g_stream_t s, const q4a_fitq_amd_bp4 & arg, int32_t tc, unsigned gx, unsigned gy) {
    const dim3 nt((unsigned) q4k_fitq_amd_dec_nt);
    const dim3 grid(gx, gy, 1u);
    void (*k)(const q4a_fitq_amd_bp4) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_amd_plain8_bp4_full_entry<1>; break;
        case 2: k = &q4g_fitq_amd_plain8_bp4_full_entry<2>; break;
        case 4: k = &q4g_fitq_amd_plain8_bp4_full_entry<4>; break;
        default: k = &q4g_fitq_amd_plain8_bp4_full_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, 0, s, arg);
    q4g_fitq_check_err("fitq_amd_plain8_bp4_full");
}

void q4g_fitq_amd_launch_bp4_hi4(q4g_stream_t s, const q4a_fitq_amd_bp4 & arg, int32_t tc, unsigned gx, unsigned gy) {
    const dim3 nt((unsigned) q4k_fitq_amd_dec_nt);
    const dim3 grid(gx, gy, 1u);
    void (*k)(const q4a_fitq_amd_bp4) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_amd_plain8_bp4_hi4_entry<1>; break;
        case 2: k = &q4g_fitq_amd_plain8_bp4_hi4_entry<2>; break;
        case 4: k = &q4g_fitq_amd_plain8_bp4_hi4_entry<4>; break;
        default: k = &q4g_fitq_amd_plain8_bp4_hi4_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, 0, s, arg);
    q4g_fitq_check_err("fitq_amd_plain8_bp4_hi4");
}

void q4g_fitq_amd_launch_bp4_stage1(q4g_stream_t s, const q4a_fitq_amd_bp4 & arg, int32_t tc, unsigned gx,
                                    unsigned gy) {
    const dim3   nt((unsigned) q4k_fitq_amd_dec_nt);
    const dim3   grid(gx, gy, 1u);
    const size_t lds = (size_t) tc * 32u * sizeof(uint64_t);
    void (*k)(const q4a_fitq_amd_bp4) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_amd_bp4_stage1_entry<1>; break;
        case 2: k = &q4g_fitq_amd_bp4_stage1_entry<2>; break;
        case 4: k = &q4g_fitq_amd_bp4_stage1_entry<4>; break;
        default: k = &q4g_fitq_amd_bp4_stage1_entry<8>; break;
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_amd_bp4_stage1");
}

void q4g_fitq_amd_launch_slab128(q4g_stream_t s, const q4a_fitq_amd_dec & arg, int32_t tc, int32_t rot_k, unsigned gx,
                                 unsigned gy, unsigned gz, bool swiglu_f32 = false) {
    const dim3   nt((unsigned) q4k_fitq_amd_dec_nt);
    const dim3   grid(gx, gy, gz);
    const size_t lds =
        rot_k > 0 ? q4k_fitq_amd_slab128_fused_lds(tc, rot_k, arg.ks) : q4k_fitq_amd_dec_lds(tc);
    void (*k)(const q4a_fitq_amd_dec) = nullptr;
    if (rot_k == 2048) {
        k = &q4g_fitq_amd_slab128_entry<1, 2048, false>;
    } else if (rot_k == 512) {
        k = swiglu_f32 ? &q4g_fitq_amd_slab128_entry<1, 512, true> : &q4g_fitq_amd_slab128_entry<1, 512, false>;
    } else {
        switch (tc) {
            case 1: k = &q4g_fitq_amd_slab128_entry<1, 0, false>; break;
            case 2: k = &q4g_fitq_amd_slab128_entry<2, 0, false>; break;
            case 4: k = &q4g_fitq_amd_slab128_entry<4, 0, false>; break;
            default: k = &q4g_fitq_amd_slab128_entry<8, 0, false>; break;
        }
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_amd_slab128");
}

void q4g_fitq_amd_launch_dec512(q4g_stream_t s, const q4a_fitq_amd_dec & arg, int32_t tc, int32_t rot_k, unsigned gx,
                                unsigned gy) {
    const dim3   nt((unsigned) q4k_fitq_amd_dec512_nt);
    const dim3   grid(gx, gy, 1u);
    const size_t lds =
        rot_k > 0 ? q4k_fitq_amd_dec512_fused_lds(tc, rot_k) : q4k_fitq_amd_dec512_lds(tc);
    void (*k)(const q4a_fitq_amd_dec) = nullptr;
    if (rot_k == 2048) {
        k = &q4g_fitq_amd_dec512_entry<1, 2048>;
    } else {
        switch (tc) {
            case 1: k = &q4g_fitq_amd_dec512_entry<1, 0>; break;
            case 2: k = &q4g_fitq_amd_dec512_entry<2, 0>; break;
            case 4: k = &q4g_fitq_amd_dec512_entry<4, 0>; break;
            default: k = &q4g_fitq_amd_dec512_entry<8, 0>; break;
        }
    }
    Q4_LAUNCH(k, grid, nt, lds, s, arg);
    q4g_fitq_check_err("fitq_amd_dec512");
}

bool q4g_fitq_amd_can_fuse_rot(int32_t K, int32_t rot_in, int32_t tn, bool is_shared_moe) {
    (void) is_shared_moe;
    return tn == 1 && rot_in == K && K == 2048;
}

size_t q4g_fitq_amd_smem_lim(const q4_gpu_caps * caps) {
    return (caps != nullptr && caps->smem_per_block > 0 && caps->smem_per_block < Q4_LDS_MAX) ? caps->smem_per_block
                                                                                              : (size_t) Q4_LDS_MAX;
}

// HIP XTX-guarded check for fusing MoE SwiGLU into the downstream rot512 / slab128<1,512> input load:
// moe_up writes raw FP32 [gate|up] directly to a.act (stride 2*n_ff) and skips q4g_fitq_moe_swiglu_entry.
inline bool q4g_fitq_amd_can_fuse_moe_swiglu(const q4a_moe & a, const q4_gpu_caps * caps) {
    return caps != nullptr && caps->sched_units() >= 32 &&
           q4a_moe_merged(a) && a.T > 0 && a.T <= 8 &&
           a.k_il == a.k0 && a.n_ff == 512 && a.lda == 2 * a.n_ff &&
           a.gate_up.type == q4::T_FITQ && a.gate_up.fitq != nullptr &&
           a.down.type == q4::T_FITQ && a.down.fitq != nullptr &&
           a.down.fitq_rot_in == 512 && a.down.fitq_rot_out == 128 &&
           (a.n_embd & 127) == 0 &&
           q4g_fitq_amd_smem_lim(caps) >= q4k_fitq_amd_slab128_fused_lds(1, 512, 1);
}

int32_t q4g_fitq_amd_mma_min_t(const q4_gpu_caps * caps) {
    static const int32_t env_v = [] {
        const char * e = std::getenv("MAYA_Q4_GPU_FITQ_MMA_MIN_T");
        return (e != nullptr && *e != '\0') ? std::atoi(e) : 0;
    }();
    if (env_v > 0) {
        return env_v;
    }
    if (caps != nullptr && caps->fitq_tc_min_t > 0) {
        return caps->fitq_tc_min_t;
    }
    return (caps != nullptr && caps->warp > 0) ? caps->warp : 32;
}

// Resolve split-K buffer + planned ks for AMD slab128: prefers the creation-time pre-zeroed split-K prefix
// carved from scratch; falls back to transient scratch + async memset when called standalone with a smaller buffer.
template <typename Bump>
int32_t q4g_fitq_amd_prepare_splitk(q4g_stream_t s, int32_t N, int32_t n_slots, int32_t K, int32_t tc, int32_t gz,
                                    const q4_gpu_caps * caps, const q4_fitq_splitk_view & sk_view, Bump & bp,
                                    int32_t *& acc_out, uint32_t *& cnt_out) {
    const int32_t n_slabs_total = (N / 128) * n_slots * gz;
    if (sk_view.acc_i32 != nullptr && sk_view.done_cnt != nullptr && sk_view.max_tc >= tc) {
        const int32_t max_sl = sk_view.cap_slabs / std::max(gz, 1);
        const int32_t ks_amd = q4k_fitq_amd_plan_ks(N, n_slots, K, tc, caps, max_sl);
        if (ks_amd > 1) {
            acc_out = sk_view.acc_i32;
            cnt_out = sk_view.done_cnt;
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
        (void) Q4G(MemsetAsync)(acc_out, 0, (size_t) acc_n * sizeof(int32_t), s);
        (void) Q4G(MemsetAsync)(cnt_out, 0, (size_t) cnt_n * sizeof(uint32_t), s);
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

bool q4g_fitq_has_cu_dec(const q4_gpu_caps * caps) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    (void) caps;
    return q4g_fitq_cu_dec_capable_cur();
#else
    (void) caps;
    return false;
#endif
}

bool q4g_fitq_has_tc_f16(const q4_gpu_caps * caps) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    (void) caps;
    return q4g_fitq_tc_f16_capable_cur();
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

bool q4g_fitq_rot_a8_fits_smem(int32_t K, const q4_gpu_caps * caps) {
    if (K > q4k_fitq_a8_max_fused_k) {
        return false;
    }
    const size_t blk_smem = (caps != nullptr && caps->smem_per_block > 0) ? caps->smem_per_block : 49152u;
    return q4k_fitq_rot_a8_lds(K, q4k_fitq_nt) <= blk_smem;
}

// Launch canonical input rotation for any power-of-2 rot_in dividing K: fits sub_rot <= rot_in into block SMEM
// (caps->smem_per_block) and completes any wider butterflies in global memory with bit-identical Sylvester order.
void q4g_fitq_launch_rot_in(q4g_stream_t s, const q4a_fitq_rot & r_in, int32_t n_rows, unsigned gx,
                            const q4_gpu_caps * caps, const char * tag) {
    const dim3    nt((unsigned) q4k_fitq_nt);
    const int32_t rot_in   = r_in.rot_in > 1 ? r_in.rot_in : 1;
    const size_t  blk_smem = (caps != nullptr && caps->smem_per_block > 0) ? caps->smem_per_block : 49152u;
    const int32_t sub_rot  = q4k_fitq_max_smem_rot(rot_in, blk_smem);
    const int32_t rot_by   = rot_in > 1 ? (r_in.K / sub_rot) : ((r_in.K + q4k_fitq_nt - 1) / q4k_fitq_nt);
    q4a_fitq_rot  ra       = r_in;
    ra.rot_in              = rot_in;
    ra.sub_rot             = sub_rot;
    Q4_LAUNCH(q4g_fitq_rot_in_entry, dim3(gx, (unsigned) rot_by, 1u), nt, q4k_fitq_rot_lds(sub_rot), s, ra);
    q4g_fitq_check_err(tag);
    if (sub_rot < rot_in && n_rows > 0) {
        const unsigned fgx = (unsigned) (((r_in.K / 2) + q4k_fitq_nt - 1) / q4k_fitq_nt);
        for (int32_t h = sub_rot; h < rot_in; h <<= 1) {
            q4a_fitq_fwht_stage st{};
            st.y      = r_in.y;
            st.n_rows = n_rows;
            st.K      = r_in.K;
            st.rot_in = rot_in;
            st.h      = h;
            st.scale  = (h == (rot_in >> 1)) ? q4k_fitq_inv_sqrt_pow2(rot_in) : 1.0f;
            Q4_LAUNCH(q4g_fitq_fwht_stage_entry, dim3(fgx, (unsigned) n_rows, 1u), nt, 0, s, st);
            q4g_fitq_check_err("fitq_fwht_stage");
        }
    }
}

// Launch Stage 1 (rot_a8): uses single-pass fused kernel when K fits block SMEM (<= 4096), else 2-pass rot_in + quant_row_a8.
void q4g_fitq_run_rot_a8(q4g_stream_t s, const q4a_fitq_rot_a8 & ra, int32_t rot_in, int32_t n_rows, unsigned gx,
                         float * xrot_tmp, const q4_gpu_caps * caps) {
    const dim3 nt((unsigned) q4k_fitq_nt);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (ra.xh == nullptr && rot_in == ra.K &&
        (ra.K == 512 || (ra.swiglu_bf16 == 0 && (ra.K == 1024 || ra.K == 2048 || ra.K == 4096 || ra.K == 8192)))) {
        if (ra.K == 512) {
            const int32_t warp = (caps != nullptr && caps->warp > 0) ? caps->warp : 32;
            const int32_t nw   = q4k_fitq_amd_rot_nt / warp;
            const dim3    grid = (ra.mode == 2) ? dim3(gx, (unsigned) (64 / nw), 1u)
                                                : dim3((gx + (unsigned) nw - 1u) / (unsigned) nw, 1u, 1u);
            if (ra.swiglu_bf16 != 0) {
                Q4_LAUNCH(q4g_fitq_amd_rot512_swiglu_bf16_entry, grid, dim3((unsigned) q4k_fitq_amd_rot_nt), 0, s, ra);
                q4g_fitq_check_err("fitq_amd_rot512_swiglu_bf16");
            } else {
                Q4_LAUNCH(q4g_fitq_amd_rot512_entry, grid, dim3((unsigned) q4k_fitq_amd_rot_nt), 0, s, ra);
                q4g_fitq_check_err("fitq_amd_rot512");
            }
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
        if (ra.mode == 2) {
            if (ra.swiglu_bf16 != 0) {
                const unsigned gy = (ra.swiglu_bf16 == 2 && ra.k0 == 128) ? 16u : 8u;
                Q4_LAUNCH(q4g_fitq_rot_a8_w512_swiglu_bf16_entry, dim3(gx, gy, 1u), nt, 0, s, ra);
                q4g_fitq_check_err("fitq_rot_a8_w512_swiglu_bf16");
            } else {
                Q4_LAUNCH(q4g_fitq_rot_a8_w512_entry, dim3(gx, 8u, 1u), nt, 0, s, ra);
                q4g_fitq_check_err("fitq_rot_a8_w512");
            }
            return;
        } else if (ra.swiglu_bf16 == 0) {
            const size_t lds512 = q4k_fitq_rot_a8_lds(512, 128);
            const size_t sm_lim = (caps->smem_per_block > 0) ? caps->smem_per_block : (size_t) 49152u;
            if (lds512 <= sm_lim) {
                auto * k = &q4g_fitq_rot_a8_fast_k_entry<512, 128>;
                Q4_LAUNCH(k, dim3(gx, 1u, 1u), dim3(128u), lds512, s, ra);
                q4g_fitq_check_err("fitq_rot_a8_fast_k512");
            } else {
                Q4_LAUNCH(q4g_fitq_rot_a8_w512_1w_entry, dim3(gx, 1u, 1u), dim3(32u), 0, s, ra);
                q4g_fitq_check_err("fitq_rot_a8_w512_1w");
            }
            return;
        }
    }
    if (ra.swiglu_bf16 == 0 && ra.xh == nullptr && rot_in == ra.K && (ra.K == 2048 || ra.K == 4096) &&
        caps != nullptr && caps->warp == 32) {
        const dim3   grid   = (ra.mode == 2) ? dim3(gx, 64u, 1u) : dim3(gx, 1u, 1u);
        const int    nt_k   = 512;
        const size_t lds_k  = q4k_fitq_rot_a8_lds(ra.K, nt_k);
        const size_t sm_lim = (caps->smem_per_block > 0) ? caps->smem_per_block : (size_t) 49152u;
        if (lds_k <= sm_lim) {
            if (ra.K == 2048) {
                auto * k = &q4g_fitq_rot_a8_fast_k_entry<2048, 512>;
                Q4_LAUNCH(k, grid, dim3(512u), lds_k, s, ra);
            } else {
                auto * k = &q4g_fitq_rot_a8_fast_k_entry<4096, 512>;
                Q4_LAUNCH(k, grid, dim3(512u), lds_k, s, ra);
            }
            q4g_fitq_check_err("fitq_rot_a8_fast_k");
            return;
        }
    }
#endif
    if (q4g_fitq_rot_a8_fits_smem(ra.K, caps)) {
        const dim3 grid = (ra.mode == 2) ? dim3(gx, 64u, 1u) : dim3(gx, 1u, 1u);
        Q4_LAUNCH(q4g_fitq_rot_a8_entry, grid, nt, q4k_fitq_rot_a8_lds(ra.K, q4k_fitq_nt), s, ra);
        q4g_fitq_check_err("fitq_rot_a8");
        return;
    }
    q4a_fitq_rot r0{};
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
    q4g_fitq_launch_rot_in(s, r0, n_rows, gx, caps, "fitq_rot_in_a8");

    q4a_fitq_rot_a8 q1 = ra;
    q1.xrot_in         = xrot_tmp;
    q1.T               = n_rows;
    Q4_LAUNCH(q4g_fitq_quant_row_a8_entry, dim3((unsigned) n_rows, 1u, 1u), nt, q4k_fitq_quant_row_lds(q4k_fitq_nt), s,
              q1);
    q4g_fitq_check_err("fitq_quant_row_a8");
}

void q4g_fitq_mm_fast(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                      const q4_gpu_caps * caps, bool swiglu_bf16 = false, int32_t tile_max = 64) {
    const int32_t K        = a.w.n_in;
    const int32_t N        = a.w.n_out;
    const int32_t rot_in   = a.w.fitq_rot_in > 1 ? a.w.fitq_rot_in : 1;
    const int32_t rot_out  = a.w.fitq_rot_out > 1 ? a.w.fitq_rot_out : 1;
    const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t n_blocks = N / blk_rows;
    const int32_t n_strips = N / 16;
    // Integer-exact matrix-unit GEMM (cc >= 8.0 INT8 IMMA for prompt & non-slab128 shapes; coalesced cu_slab128
    // for T <= 8 decode/verify where available; FP16 TC above fitq_tc_min_t when IMMA is unavailable).
    const int32_t eff_cu      = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
    const int32_t sched_cu    = (caps != nullptr && caps->sched_units() > 0) ? caps->sched_units() : eff_cu;
    (void) eff_cu;
    (void) sched_cu;
    const int32_t cu_tc_min_t = (caps != nullptr && caps->fitq_tc_min_t > 0) ? caps->fitq_tc_min_t : 16;
#if Q4K_FITQ_IMMA_HOST_ENABLED
    const bool    use_imma    = q4g_fitq_has_imma(s, caps) && rot_out <= 128 && ((rot_out & (rot_out - 1)) == 0);
#else
    const bool    use_imma    = false;
#endif
    const bool    use_cu_dec  = q4g_fitq_has_cu_dec(caps);
    (void) use_cu_dec;
    const bool    v70_split_p8 =
        (caps != nullptr && caps->cc == 70 && a.tiles == nullptr && a.epi == q4_epi_none &&
         a.n_lo >= 11 && a.n_lo <= 15 && rot_out <= 1 && (N & 127) == 0 && (K & 255) == 0);
    const bool    use_tc      = !v70_split_p8 && !use_imma && q4g_fitq_has_tc_f16(caps) &&
                                (a.tiles != nullptr || a.T > cu_tc_min_t);
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    const size_t  hip_smem_lim = q4g_fitq_amd_smem_lim(caps);
    const int32_t hip_mma_min  = q4g_fitq_amd_mma_min_t(caps);
    const bool    use_hip_raw  = q4g_fitq_has_mma_amd() && (a.tiles != nullptr || a.T > hip_mma_min);
    const bool    use_hip_fused =
        use_hip_raw && rot_out == 128 && (N & 127) == 0 && (K & 63) == 0 &&
        hip_smem_lim >= q4k_fitq_mma_amd_slab128_lds();
    if (use_hip_raw && (K & 63) != 0) {
        static bool noted_k64 = false;
        if (!noted_k64) {
            noted_k64 = true;
            fprintf(stderr, "q4g_fitq_mm_fast: K=%d not a multiple of 64; routing HIP MMA to general dp4a path\n", K);
        }
    }
    const bool    use_hip = use_hip_fused || (use_hip_raw && (K & 63) == 0 && hip_smem_lim >= q4k_fitq_mma_amd_lds());
#else
    const bool    use_hip       = false;
    const bool    use_hip_fused = false;
#endif
    const bool    use_mma       = use_imma || use_tc || use_hip;
    const bool    big_k         = !q4g_fitq_rot_a8_fits_smem(K, caps);
    const auto    sk_view       = q4_fitq_carve_splitk(scratch, scratch_floats, caps);
    const uint64_t work_base    = sk_view.reserved_floats;
    const uint64_t work_cap     = scratch_floats > work_base ? (scratch_floats - work_base) : 0ull;

    if (a.tiles == nullptr) {
        // 2-D dense fast path: integer-exact IMMA (cc >= 8.0) / slab128+FP16 TC / HIP WMMA+MFMA / dp4a fallback.
        const uint64_t per_row_act =
            q4g_fitq_align4((uint64_t) (K / 4)) + (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull;
        const bool     tc_fused  = use_tc && (rot_out <= 1 || (rot_out == 128 && (N & 127) == 0));
        const bool     cu_fused  = use_cu_dec && !use_tc && (rot_out <= 1 || rot_out == 128) && (N & 127) == 0 && (K & 15) == 0;
        const bool     need_part =
            (use_imma || tc_fused || cu_fused || use_hip_fused) ? false : (use_hip ? (rot_out > 1) : true);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const bool     use_v70    = use_tc && q4g_fitq_tc_v70_capable_cur();
        const bool     want128_ok = use_v70 && (a.T >= 128) &&
                                    ((int64_t) ((N + 127) / 128) * (int64_t) ((a.T + 127) / 128) >= (int64_t) eff_cu);
#endif
        const uint64_t per_row =
            per_row_act + (need_part ? q4g_fitq_align4((uint64_t) N) : 0ull);
        if (scratch == nullptr || work_cap < per_row + 64ull) {
            throw q4::error("q4g_fitq_mm_fast: insufficient FITQ device scratch");
        }
        uint64_t  act_base    = work_base;
        uint64_t  act_cap     = work_cap;
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        int32_t * w_i8_buf    = nullptr;
        constexpr int32_t hip_dense_tn = 128;  // N-tile width of dense128x128 (at least one full output tile)
        const bool hip_dense_occ =
            ((int64_t) (N / 128) * (int64_t) ((a.T + 127) / 128) >= (int64_t) eff_cu);
        if (use_hip_fused && a.T >= hip_dense_tn && hip_dense_occ && (K & 63) == 0 &&
            hip_smem_lim >= q4k_fitq_mma_amd_dense128x128_lds()) {
            const uint64_t need_w = q4g_fitq_align4((uint64_t) N * (uint64_t) (K / 4));
            if (work_cap >= need_w + (uint64_t) hip_dense_tn * per_row_act + 128ull) {
                w_i8_buf = reinterpret_cast<int32_t *>(scratch + work_base);
                act_base = work_base + need_w;
                act_cap  = work_cap - need_w;
                q4a_fitq_amd_deq_w dw{};
                dw.w    = a.w;
                dw.w_i8 = w_i8_buf;
                Q4_LAUNCH(q4g_fitq_amd_deq_w_i8_entry, dim3((unsigned) (N / 16), (unsigned) ((K + 255) / 256), 1u),
                          dim3((unsigned) q4k_fitq_amd_nt), q4k_fitq_amd_deq_w_lds(), s, dw);
                q4g_fitq_check_err("fitq_amd_deq_w_i8");
            }
        }
#endif
        // Bound tokens per launch by scratch capacity and grid-Y limit (65535); keep T <= 32 chunking invariant.
        const uint64_t max_t_cap = std::min<uint64_t>(65535ull, (act_cap - 64ull) / per_row);
        int32_t        max_t     = (int32_t) std::min<uint64_t>((uint64_t) a.T, max_t_cap);
        if (a.T <= 32 && max_t > 32) {
            max_t = 32;
        }
        if (max_t < 1) {
            max_t = 1;
        }
        // For portable dp4a decode/verify (T <= 32), plan ks with T_ref = 32 so split-K is independent of T.
        const uint64_t part_cap_32 =
            act_cap > (32ull * per_row_act + 64ull) ? (act_cap - 32ull * per_row_act - 64ull) : 0ull;
        const int32_t ks_dec = (!use_mma && a.T <= 32) ? q4k_fitq_plan_ks(N, 1, K, caps, part_cap_32, 32) : 1;

#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (v70_split_p8 && a.n_lo == 12 && a.y2 != nullptr) {
            (void) Q4G(MemsetAsync)(a.y2, 0, 192u, s);
            q4g_fitq_check_err("fitq_v70_p8_zero");
        }
#endif
        for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
            const int32_t tn = std::min(max_t, a.T - t0);
            q4g_fitq_bump bp{scratch, scratch_floats, act_base};
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
            if (!use_hip && rot_out == 128 && (N & 127) == 0 && (K & 15) == 0 && tn <= 4 &&
                q4g_fitq_amd_can_fuse_rot(K, rot_in, tn, false)) {
                constexpr int32_t max_fused_wgs = 64;
                const int32_t     tc            = (tn <= 1) ? 1 : (tn <= 2 ? 2 : 4);
                const int32_t     n_slabs       = N / 128;
                const int32_t max_sl =
                    (sk_view.acc_i32 != nullptr && sk_view.max_tc >= tc) ? sk_view.cap_slabs : 65536;
                const int32_t ks_plan = q4k_fitq_amd_plan_ks(N, 1, K, tc, caps, max_sl);
                if (ks_plan == 1 && n_slabs <= max_fused_wgs) {
                    if (n_slabs >= sched_cu && hip_smem_lim >= q4k_fitq_amd_dec512_fused_lds(tc, K)) {
                        q4a_fitq_amd_dec ha{};
                        ha.mm      = a;
                        ha.x_in    = a.x;
                        ha.ldx_in  = a.ldx;
                        ha.t_off   = t0;
                        ha.t_count = tn;
                        ha.ks      = 1;
                        ha.tc_cap  = tc;
                        ha.mode    = 0;
                        q4g_fitq_amd_launch_dec512(s, ha, tc, K, (unsigned) n_slabs, 1u);
                        continue;
                    }
                    if (hip_smem_lim >= q4k_fitq_amd_slab128_fused_lds(tc, K, 1)) {
                        q4a_fitq_amd_dec ha{};
                        ha.mm      = a;
                        ha.x_in    = a.x;
                        ha.ldx_in  = a.ldx;
                        ha.t_off   = t0;
                        ha.t_count = tn;
                        ha.ks      = 1;
                        ha.tc_cap  = tc;
                        ha.mode    = 0;
                        q4g_fitq_amd_launch_slab128(s, ha, tc, K, (unsigned) n_slabs, 1u, 1u);
                        continue;
                    }
                }
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (!v70_split_p8 && tn == 1 && use_cu_dec && !use_tc && (rot_out <= 1 || rot_out == 128) && (N & 127) == 0 &&
                (K & 15) == 0) {
                const int32_t n_slabs = N / 128;
                const bool    need_sk = (sk_view.acc_i32 != nullptr) && ((int64_t) n_slabs < (int64_t) eff_cu * 2);
                const int32_t ks_cu   = need_sk ? q4k_fitq_cu_plan_ks(N, 1, K, caps, sk_view.cap_slabs) : 1;
                const int32_t rot_k   = q4g_fitq_cu_pick_rot_k(K, rot_in, (int64_t) n_slabs * (int64_t) ks_cu, eff_cu, caps);
                if (rot_k > 0) {
                    q4a_fitq_cu_dec ca{};
                    ca.mm       = a;
                    ca.acc_i32  = sk_view.acc_i32;
                    ca.done_cnt = sk_view.done_cnt;
                    ca.t_off    = t0;
                    ca.t_count  = 1;
                    ca.ks       = ks_cu;
                    ca.mode     = 0;
                    q4g_fitq_cu_launch_slab128(s, ca, 1, (unsigned) n_slabs, (unsigned) ks_cu, 1u, rot_k);
                    continue;
                }
            }
#endif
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

#if Q4K_FITQ_IMMA_HOST_ENABLED
            if (use_imma) {
                const int32_t n_slabs = (N + 127) >> 7;
                // Cross-over between decode/verify (<= 16 tokens) and prompt imma_gemm follows caps->fitq_tc_min_t.
                const int32_t imma_gemm_min_t = (caps != nullptr && caps->fitq_tc_min_t > 0)
                                                    ? caps->fitq_tc_min_t
                                                    : q4k_fitq_imma_mv_max_t;
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
                // Prefer coalesced 64B/128B cu_slab128 (with zero-memset pre-zeroed sk_view and warp-shuffle c0)
                // across the full decode/verify range (tn <= imma_gemm_min_t, including multi-stream MTP projections
                // at a.T = 4*T = 12..16) and small-N verify batches (tn <= 32) where imma_gemm under-fills eff_cu.
                static const bool tc_min_t_ovr = q4_fitq_tc_min_t_env() > 0;
                const int32_t     sk_cap       = (sk_view.acc_i32 != nullptr) ? sk_view.cap_slabs : 0;
                if (use_cu_dec &&
                    q4k_fitq_imma_prefer_cu_slab128(N, K, tn, rot_out, imma_gemm_min_t, tc_min_t_ovr, sk_cap, caps)) {
                    const int32_t tc      = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
                    const int32_t gz      = (tn + tc - 1) / tc;
                    const bool    need_sk = (sk_view.acc_i32 != nullptr) &&
                                            ((int64_t) n_slabs * (int64_t) gz < (int64_t) eff_cu * 2);
                    const int32_t ks_cu   = need_sk ? q4k_fitq_cu_plan_ks(N, gz, K, caps, sk_view.cap_slabs) : 1;
                    q4a_fitq_cu_dec ca{};
                    ca.mm       = a;
                    ca.xq       = xq;
                    ca.x_scale  = x_scale;
                    ca.x_sum    = x_sum;
                    ca.acc_i32  = sk_view.acc_i32;
                    ca.done_cnt = sk_view.done_cnt;
                    ca.t_off    = t0;
                    ca.t_count  = tn;
                    ca.ks       = ks_cu;
                    ca.mode     = 0;
                    q4g_fitq_cu_launch_slab128(s, ca, tc, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) gz);
                    continue;
                }
#endif
                if (tn <= q4k_fitq_imma_mv_max_t && tn <= imma_gemm_min_t) {
                    const int32_t  tn_tiles = (tn <= 8) ? 1 : 2;
                    const uint64_t rem_f    = bp.cap > bp.pos ? (bp.cap - bp.pos) : 0ull;
                    int32_t *      tmp_i32  = (rem_f > 0ull) ? reinterpret_cast<int32_t *>(bp.base + bp.pos) : nullptr;
                    int32_t *      acc_p    = nullptr;
                    uint32_t *     cnt_p    = nullptr;
                    const int32_t  eff_ks =
                        q4g_fitq_imma_prepare_splitk(s, N, 1, K, tn_tiles, caps, sk_view, tmp_i32, rem_f, acc_p, cnt_p);
                    q4a_fitq_imma_mv ia{};
                    ia.mm       = a;
                    ia.xq       = xq;
                    ia.x_scale  = x_scale;
                    ia.x_sum    = x_sum;
                    ia.acc_i32  = acc_p;
                    ia.done_cnt = cnt_p;
                    ia.t_off    = t0;
                    ia.t_count  = tn;
                    ia.ks       = eff_ks;
                    ia.mode     = 0;
                    q4g_fitq_launch_imma_mv(s, ia, tn_tiles, (unsigned) n_slabs, (unsigned) eff_ks, 1u);
                } else {
                    const int32_t bn  = q4k_fitq_imma_plan_bn(N, tn, caps);
                    const int32_t gm  = q4k_fitq_imma_plan_swizzle(K, caps);
                    const int32_t n_n = (tn + bn - 1) / bn;
                    q4a_fitq_imma_gemm ga{};
                    ga.mm      = a;
                    ga.xq      = xq;
                    ga.x_scale = x_scale;
                    ga.x_sum   = x_sum;
                    ga.t_off   = t0;
                    ga.t_count = tn;
                    ga.gm      = gm;
                    ga.grouped = 0;
                    q4g_fitq_launch_imma_gemm(s, ga, bn, dim3((unsigned) (n_slabs * n_n), 1u, 1u));
                }
                continue;
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (use_tc) {
                const bool    direct_out = tc_fused;
                float *       part_f32   = direct_out ? nullptr : bp.take<float>((uint64_t) tn * (uint64_t) N);
                const int32_t gm         = q4k_fitq_plan_swizzle(K, caps);
                const int32_t n_m        = (N + 127) / 128;
                bool          launched   = false;
                if (use_v70) {
                    const bool use128 = want128_ok && (tn >= 128) && a.epi != q4_epi_bf16 && a.y2 == nullptr &&
                                        ((int64_t) n_m * (int64_t) ((tn + 127) / 128) >= (int64_t) eff_cu);
                    q4a_fitq_tc_f16 ta{};
                    ta.mm         = a;
                    ta.xq         = xq;
                    ta.x_scale    = x_scale;
                    ta.x_sum      = x_sum;
                    ta.part_f32   = part_f32;
                    ta.fold_buf   = nullptr;
                    ta.t_off      = t0;
                    ta.t_count    = tn;
                    ta.gm         = gm;
                    ta.grouped    = 0;
                    ta.direct_out = direct_out ? 1 : 0;
                    if (use128) {
                        const int32_t  n_n128   = (tn + 127) / 128;
                        const uint64_t rem_f    = bp.cap > bp.pos ? (bp.cap - bp.pos) : 0ull;
                        const uint64_t max_rows = (K > 0) ? ((rem_f * 2ull) / (uint64_t) K) : 0ull;
                        const int32_t  strip    = (int32_t) std::min<uint64_t>((uint64_t) N, (max_rows & ~127ull));
                        const bool     do_predeq = (n_n128 >= 2) && (strip >= 128) && ((K & 31) == 0) &&
                                                   ((int64_t) ((strip + 127) / 128) * (int64_t) n_n128 >= (int64_t) eff_cu);
                        if (do_predeq) {
                            uint16_t * w_f16 = bp.take<uint16_t>((uint64_t) strip * (uint64_t) K);
                            for (int32_t m0 = 0; m0 < N; m0 += strip) {
                                const int32_t mc   = std::min(strip, N - m0);
                                const int32_t nm_c = (mc + 127) / 128;
                                q4a_fitq_v70_deq_w dw{};
                                dw.w       = a.w;
                                dw.dst     = w_f16;
                                dw.row_off = m0;
                                dw.n_rows  = mc;
                                Q4_LAUNCH(q4g_fitq_v70_deq_w_entry, dim3((unsigned) nm_c, (unsigned) (K / 32), 1u),
                                          dim3((unsigned) q4k_fitq_tc_v70_bn128_nt), 0, s, dw);
                                ta.w_f16   = w_f16;
                                ta.m_off   = m0;
                                ta.m_count = mc;
                                q4g_fitq_launch_tc_v70_bn128(s, ta, dim3((unsigned) (nm_c * n_n128), 1u, 1u), true);
                            }
                        } else {
                            q4g_fitq_launch_tc_v70_bn128(s, ta, dim3((unsigned) (n_m * n_n128), 1u, 1u), false);
                        }
                    } else {
                        const int32_t n_n64 = (tn + 63) / 64;
                        q4g_fitq_launch_tc_v70_bn64(s, ta, dim3((unsigned) (n_m * n_n64), 1u, 1u));
                    }
                    q4g_fitq_check_err("fitq_tc_v70");
                    launched = true;
                }
                if (!launched) {
                    const int32_t bn  = q4k_fitq_tc_pick_bn(N, tn, caps);
                    const int32_t n_n = (tn + bn - 1) / bn;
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
                    q4g_fitq_launch_tc_f16(s, ta, dim3((unsigned) (n_m * n_n), 1u, 1u), bn, caps);
                    q4g_fitq_check_err("fitq_tc_f16");
                }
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
                    int32_t *     acc_sk  = nullptr;
                    uint32_t *    cnt_sk  = nullptr;
                    const int32_t ks_amd =
                        (hip_smem_lim >= q4k_fitq_amd_dec_lds(tc))
                            ? q4g_fitq_amd_prepare_splitk(s, N, 1, K, tc, gz, caps, sk_view, bp, acc_sk, cnt_sk)
                            : 1;
                    if (ks_amd == 1 && n_slabs * gz >= sched_cu && hip_smem_lim >= q4k_fitq_amd_dec512_lds(tc)) {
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
                        q4g_fitq_amd_launch_dec512(s, ha, tc, 0, (unsigned) n_slabs, (unsigned) gz);
                        continue;
                    }
                    if (hip_smem_lim >= q4k_fitq_amd_dec_lds(tc)) {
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
                        q4g_fitq_amd_launch_slab128(s, ha, tc, 0, (unsigned) n_slabs, (unsigned) ks_amd, (unsigned) gz);
                        continue;
                    }
                }
            }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
            if (tn >= 16 && use_cu_dec && !use_tc && caps != nullptr && caps->cc >= 61 && caps->cc < 70 &&
                q4g_p4_compiled() && (rot_out <= 1 || rot_out == 128) && (N & 127) == 0 && (K & 15) == 0) {
                const int32_t n_slabs = N >> 7;
                const int32_t n_nt    = (tn + 63) >> 6;
                q4a_fitq_p4_gemm pa{};
                pa.mm      = a;
                pa.xq      = xq;
                pa.x_scale = x_scale;
                pa.x_sum   = x_sum;
                pa.t_off   = t0;
                pa.t_count = tn;
                pa.grouped = 0;
                if (q4g_p4_fitq_dense_mm(s, pa, n_slabs, n_nt)) {
                    continue;
                }
            }
            if (use_cu_dec && !use_tc && (rot_out <= 1 || rot_out == 128) && (N & 127) == 0 && (K & 15) == 0) {
                const int32_t tc      = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
                const int32_t n_slabs = N / 128;
                const int32_t gz      = (tn + tc - 1) / tc;
                if (v70_split_p8) {
                    q4a_fitq_tc_f16 ta{};
                    ta.mm      = a;
                    ta.xq      = xq;
                    ta.x_scale = x_scale;
                    ta.x_sum   = x_sum;
                    ta.t_off   = t0;
                    ta.t_count = tn;
                    if (a.n_lo == 12 && a.T <= 8 && a.y2 != nullptr) {
                        const int32_t tc_s = (tn <= 1) ? 1 : 4;
                        const int32_t gz_s = (tn + tc_s - 1) / tc_s;
                        ta.gm              = tc_s;
                        // Stage 1: hi5 scan for 1..8 tokens
                        ta.mm.n_lo = 12;
                        Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<false, -1>), dim3((unsigned) n_slabs, 1u, (unsigned) gz_s),
                                  dim3((unsigned) q4k_fitq_tc_v70_bn64_nt), 512u, s, ta);
                        // Stage 1.5: seed exact lo3 (1 CTA per token)
                        ta.mm.n_lo = 13;
                        Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<true, -1>), dim3((unsigned) tn, 1u, 1u),
                                  dim3((unsigned) q4k_fitq_tc_v70_bn64_nt), 256u, s, ta);
                        // Stage 2: survivor lo3 + global atomicMax (per token in blockIdx.y)
                        ta.mm.n_lo          = 14;
                        const unsigned g2   = (unsigned) std::min<int32_t>(std::max<int32_t>(160 / tn, 40), n_slabs);
                        const size_t   lds2 = q4k_fitq_align16((size_t) K) + 64u;
                        Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<true, -1>), dim3(g2, (unsigned) tn, 1u),
                                  dim3((unsigned) q4k_fitq_tc_v70_bn64_nt), lds2, s, ta);
                        q4g_fitq_check_err("fitq_v70_p8_2stage");
                    } else {
                        const int32_t tc_s = (tn <= 1) ? 1 : 4;
                        const int32_t gz_s = (tn + tc_s - 1) / tc_s;
                        ta.gm              = tc_s;
                        Q4_LAUNCH((q4g_fitq_tc_v70_bn64_entry<false, 6>), dim3((unsigned) n_slabs, 1u, (unsigned) gz_s),
                                  dim3((unsigned) q4k_fitq_tc_v70_bn64_nt), 256u, s, ta);
                        q4g_fitq_check_err("fitq_v70_p8_multi");
                    }
                    continue;
                }
                const bool    need_sk = (sk_view.acc_i32 != nullptr) &&
                                        ((int64_t) n_slabs * (int64_t) gz < (int64_t) eff_cu * 2);
                const int32_t ks_cu   = need_sk ? q4k_fitq_cu_plan_ks(N, gz, K, caps, sk_view.cap_slabs) : 1;
                q4a_fitq_cu_dec ca{};
                ca.mm       = a;
                ca.xq       = xq;
                ca.x_scale  = x_scale;
                ca.x_sum    = x_sum;
                ca.acc_i32  = sk_view.acc_i32;
                ca.done_cnt = sk_view.done_cnt;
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
    const int32_t  tstride      = (tile_max == 128) ? 128 : 64;
    const uint64_t per_tile_act =
        (uint64_t) tstride * (q4g_fitq_align4((uint64_t) (K / 4)) + (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull);
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const bool use_p4_grp = q4g_fitq_has_cu_dec(caps) && caps != nullptr && caps->cc >= 61 && caps->cc < 70 &&
                            q4g_p4_compiled() && (rot_out <= 1 || rot_out == 128) && (N & 127) == 0 && (K & 15) == 0 &&
                            a.T >= 16;
#else
    const bool use_p4_grp = false;
#endif
    const bool     direct_out =
        use_imma ? true
                 : (use_tc ? (rot_out <= 1 || (rot_out == 128 && (N & 127) == 0))
                           : ((use_hip && rot_out <= 1) || use_hip_fused || use_p4_grp));
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    const bool grp_use_v70 = use_tc && q4g_fitq_tc_v70_capable_cur();
#else
    const bool grp_use_v70 = false;
    (void) grp_use_v70;
#endif
    const uint64_t per_tile = per_tile_act + (direct_out ? 0ull : (uint64_t) tstride * q4g_fitq_align4((uint64_t) N));
    if (scratch == nullptr || work_cap < per_tile + 64ull) {
        throw q4::error("q4g_fitq_mm_fast: insufficient FITQ device scratch for grouped prefill");
    }
    // On Pascal, leave up to 32 MiB (8M floats) of unused FITQ scratch tail for ping-pong DMA staging of RAM experts.
    const uint64_t p4_stage_res =
        (use_p4_grp && work_cap > (12ull << 20)) ? std::min<uint64_t>(8ull << 20, work_cap / 2ull) : 0ull;
    const uint64_t tile_budget = work_cap > (p4_stage_res + 64ull) ? (work_cap - p4_stage_res - 64ull) : (work_cap - 64ull);
    int32_t max_bt = (int32_t) std::min<uint64_t>((uint64_t) a.n_tiles,
                                                  std::min<uint64_t>(65535ull, tile_budget / per_tile));
    if (max_bt < 1) {
        max_bt = 1;
    }
    for (int32_t t0 = 0; t0 < a.n_tiles; t0 += max_bt) {
        const int32_t bt       = std::min(max_bt, a.n_tiles - t0);
        const int32_t tot_rows = bt * tstride;
        q4g_fitq_bump bp{scratch, scratch_floats, work_base};
        int32_t *     xq       = bp.take<int32_t>((uint64_t) tot_rows * (uint64_t) (K / 4));
        float *       x_scale  = bp.take<float>((uint64_t) tot_rows);
        int32_t *     x_sum    = bp.take<int32_t>((uint64_t) tot_rows);
        float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) tot_rows * (uint64_t) K) : nullptr;

        q4a_fitq_rot_a8 ra{};
        ra.x           = a.x;
        ra.xq          = xq;
        ra.x_scale     = x_scale;
        ra.x_sum       = x_sum;
        ra.xh          = nullptr;
        ra.fitq        = a.w.fitq;
        ra.cols        = a.cols;
        ra.tiles       = a.tiles;
        ra.K           = K;
        ra.ldx         = a.ldx;
        ra.T           = bt;
        ra.t0          = t0;
        ra.k0          = (tstride == 128) ? 128 : 0;
        ra.mode        = 2;
        ra.swiglu_bf16 = swiglu_bf16 ? (grp_use_v70 ? 2 : 1) : 0;
        q4g_fitq_run_rot_a8(s, ra, rot_in, tot_rows, (unsigned) bt, xrot_tmp, caps);

#if Q4K_FITQ_IMMA_HOST_ENABLED
        if (use_imma) {
            const int32_t n_m = (N + 127) >> 7;
            q4a_fitq_imma_gemm ga{};
            ga.mm      = a;
            ga.xq      = xq;
            ga.x_scale = x_scale;
            ga.x_sum   = x_sum;
            ga.t_off   = t0;
            ga.t_count = bt;
            ga.grouped = 1;
            q4g_fitq_launch_imma_gemm(s, ga, 64, dim3((unsigned) n_m, (unsigned) bt, 1u));
            continue;
        }
#endif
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
            if (grp_use_v70) {
                ta.m_count = (tstride == 128) ? 128 : 0;
                q4g_fitq_launch_tc_v70_bn64(s, ta, dim3((unsigned) n_m, (unsigned) bt, 1u));
                q4g_fitq_check_err("fitq_tc_v70_grouped");
            } else {
                q4g_fitq_launch_tc_f16(s, ta, dim3((unsigned) n_m, (unsigned) bt, 1u), 64, caps);
                q4g_fitq_check_err("fitq_tc_f16_grouped");
            }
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
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (use_p4_grp) {
            const uint64_t st_pos = (bp.pos + 63ull) & ~63ull;
            float *        st_ptr = (st_pos < bp.cap) ? (bp.base + st_pos) : nullptr;
            const uint64_t st_flt = (st_pos < bp.cap) ? (bp.cap - st_pos) : 0ull;
            if (q4g_p4_fitq_grouped_mm(s, a, xq, x_scale, x_sum, t0, bt, st_ptr, st_flt)) {
                continue;
            }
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
    const bool     big_k   = !q4g_fitq_rot_a8_fits_smem(K, caps);
    const int32_t  x_mult  = mr ? (shared0 ? 1 : k_il) : ((!shared0 || !shared1) ? k_il : 1);
    const int32_t  proj_n  = w0.n_out;
    const auto     sk_view    = q4_fitq_carve_splitk(scratch, scratch_floats, caps);
    const uint64_t work_base  = sk_view.reserved_floats;
    const uint64_t work_cap   = scratch_floats > work_base ? (scratch_floats - work_base) : 0ull;
    const bool     use_cu_dec = q4g_fitq_has_cu_dec(caps);
    (void) use_cu_dec;
    // Cap portable dp4a ks against T_ref = 8 so split-K never varies between T=1 and T=2..8.
    const uint64_t act_per_t = (uint64_t) x_mult * (q4g_fitq_align4((uint64_t) (K / 4)) +
                                                    (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    const uint64_t gu_per_t  = (uint64_t) k_il * q4g_fitq_align4((uint64_t) (2 * nff));
    const uint64_t fixed_8   = 8ull * (act_per_t + gu_per_t) + 64ull;
    const uint64_t part_cap8 = work_cap > fixed_8 ? (work_cap - fixed_8) : 0ull;
    const int32_t  ks        = q4k_fitq_plan_ks(proj_n, k_il, K, caps, part_cap8, 8 * k_il);
    const uint64_t need_1    = act_per_t + gu_per_t + (uint64_t) ks * (uint64_t) k_il * (uint64_t) proj_n;
    if (scratch == nullptr || work_cap < need_1 + 64ull) {
        throw q4::error("q4g_fitq_moe_up_fast: insufficient FITQ device scratch");
    }
    const uint64_t grid_t_lim = std::max<uint64_t>(1ull, 65535ull / (uint64_t) std::max<int32_t>(k_il, 1));
    int32_t max_t = (int32_t) std::min<uint64_t>(grid_t_lim,
                                                 std::min<uint64_t>((uint64_t) a.T, (work_cap - 64ull) / need_1));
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

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (rot_out == 128 && (w.n_out & 127) == 0 && (K & 15) == 0 &&
            q4g_fitq_amd_can_fuse_rot(K, rot_in, tn, is_shared)) {
            constexpr int32_t max_fused_wgs = 64;
            const int32_t     sched_cu      = (caps != nullptr && caps->sched_units() > 0) ? caps->sched_units() : 32;
            const size_t      hip_smem_lim  = q4g_fitq_amd_smem_lim(caps);
            const int32_t     n_slabs       = w.n_out / 128;
            const int32_t     tot_slabs     = n_slabs * slots;
            const int32_t max_sl =
                (sk_view.acc_i32 != nullptr && sk_view.max_tc >= 1) ? sk_view.cap_slabs : 65536;
            const int32_t ks_plan = q4k_fitq_amd_plan_ks(w.n_out, slots, K, 1, caps, max_sl);
            if (ks_plan == 1 && tot_slabs <= max_fused_wgs) {
                if (tot_slabs >= sched_cu && hip_smem_lim >= q4k_fitq_amd_dec512_fused_lds(1, K)) {
                    q4a_fitq_amd_dec ha{};
                    ha.w        = w;
                    ha.x_in     = a.cur;
                    ha.ldx_in   = a.ldx;
                    ha.k0_in    = 0;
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
                    q4g_fitq_amd_launch_dec512(s, ha, 1, K, (unsigned) n_slabs, (unsigned) slots);
                    return;
                }
                if (hip_smem_lim >= q4k_fitq_amd_slab128_fused_lds(1, K, 1)) {
                    q4a_fitq_amd_dec ha{};
                    ha.w        = w;
                    ha.x_in     = a.cur;
                    ha.ldx_in   = a.ldx;
                    ha.k0_in    = 0;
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
                    q4g_fitq_amd_launch_slab128(s, ha, 1, K, (unsigned) n_slabs, 1u, (unsigned) slots);
                    return;
                }
            }
        }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        if (tn == 1 && use_cu_dec && (rot_out <= 1 || rot_out == 128) && (w.n_out & 127) == 0 && (K & 15) == 0) {
            const int32_t eff_cu  = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
            const int32_t n_slabs = w.n_out / 128;
            const bool    need_sk = (sk_view.acc_i32 != nullptr) && ((int64_t) n_slabs * (int64_t) slots < (int64_t) eff_cu * 2);
            const int32_t ks_cu   = need_sk ? q4k_fitq_cu_plan_ks(w.n_out, slots, K, caps, sk_view.cap_slabs) : 1;
            const int32_t rot_k =
                q4g_fitq_cu_pick_rot_k(K, rot_in, (int64_t) n_slabs * (int64_t) ks_cu * (int64_t) slots, eff_cu, caps);
            if (rot_k > 0) {
                q4a_fitq_cu_dec ca{};
                ca.w        = w;
                ca.x_in     = a.cur;
                ca.ldx_in   = a.ldx;
                ca.k0_in    = 0;
                ca.sel      = a.sel;
                ca.y_moe    = y_dst;
                ca.acc_i32  = sk_view.acc_i32;
                ca.done_cnt = sk_view.done_cnt;
                ca.ldy_moe  = 2 * nff;
                ca.t_off    = t0;
                ca.t_count  = 1;
                ca.k_il     = k_il;
                ca.lsel     = a.lsel;
                ca.ks       = ks_cu;
                ca.mode     = 1;
                ca.shared_x = is_shared ? 1 : 0;
                q4g_fitq_cu_launch_slab128(s, ca, 1, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) slots, rot_k);
                return;
            }
        }
#endif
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
            const int32_t  sched_cu     = (caps != nullptr && caps->sched_units() > 0) ? caps->sched_units() : 32;
            const size_t   hip_smem_lim = q4g_fitq_amd_smem_lim(caps);
            const int32_t  n_slabs      = w.n_out / 128;
            const uint64_t part_cap     = (part_i32 != nullptr) ? ((uint64_t) ks * (uint64_t) slots * (uint64_t) proj_n) : 0ull;
            const uint64_t grp_i32      = q4g_fitq_align4(((uint64_t) slots * sizeof(q4k_fitq_moe_grp) + 3ull) / 4ull);
            const int32_t  hip_up_min_t = (caps != nullptr &&
                                           (caps->cache_bytes() > (size_t) (48u << 20) ||
                                            caps->l2_bytes > (size_t) (4u << 20)))
                                              ? 5
                                              : 3;
            bool           do_grp       = (tn >= hip_up_min_t && slots <= q4k_fitq_moe_grp_max && part_i32 != nullptr &&
                                           part_cap >= grp_i32 + 16ull);
            int32_t        tc_grp       = do_grp ? (tn <= 4 ? 4 : 8) : 1;
            if (do_grp && hip_smem_lim < q4k_fitq_amd_dec_lds(tc_grp)) {
                do_grp = false;
                tc_grp = 1;
            }
            const bool can_dec512 = (n_slabs * slots >= sched_cu && (K >> 4) >= 64 && hip_smem_lim >= q4k_fitq_amd_dec512_lds(tc_grp));
            const bool can_slab   = (hip_smem_lim >= q4k_fitq_amd_dec_lds(tc_grp));
            if (can_dec512 || can_slab) {
                q4k_fitq_moe_grp * grp_buf = nullptr;
                int32_t *          grp_cnt = nullptr;
                uint64_t           pos_i32 = 0ull;
                if (do_grp) {
                    grp_buf = reinterpret_cast<q4k_fitq_moe_grp *>(part_i32);
                    grp_cnt = part_i32 + grp_i32;
                    pos_i32 = grp_i32 + 4ull;
                    q4a_fitq_moe_grp ga{};
                    ga.sel        = a.sel;
                    ga.experts    = w.experts;
                    ga.groups     = grp_buf;
                    ga.groups_cnt = grp_cnt;
                    ga.t_off      = t0;
                    ga.tn         = tn;
                    ga.k_il       = k_il;
                    ga.lsel       = a.lsel;
                    ga.max_grp    = tc_grp;
                    q4g_fitq_launch_moe_grp(s, ga, "fitq_moe_grp_up");
                }
                if (can_dec512) {
                    q4a_fitq_amd_dec ha{};
                    ha.w          = w;
                    ha.xq         = xq;
                    ha.x_scale    = x_scale;
                    ha.x_sum      = x_sum;
                    ha.sel        = a.sel;
                    ha.groups     = grp_buf;
                    ha.groups_cnt = grp_cnt;
                    ha.y_moe      = y_dst;
                    ha.ldy_moe    = 2 * nff;
                    ha.t_off      = t0;
                    ha.t_count    = tn;
                    ha.k_il       = k_il;
                    ha.lsel       = a.lsel;
                    ha.ks         = 1;
                    ha.tc_cap     = tc_grp;
                    ha.mode       = 1;
                    ha.shared_x   = is_shared ? 1 : 0;
                    q4g_fitq_amd_launch_dec512(s, ha, tc_grp, 0, (unsigned) n_slabs, (unsigned) slots);
                    return;
                }
                q4g_fitq_bump sk_bp{reinterpret_cast<float *>(part_i32 + pos_i32),
                                    part_cap > pos_i32 ? (part_cap - pos_i32) : 0ull, 0};
                int32_t *     acc_sk = nullptr;
                uint32_t *    cnt_sk = nullptr;
                const int32_t ks_amd =
                    q4g_fitq_amd_prepare_splitk(s, w.n_out, slots, K, tc_grp, 1, caps, sk_view, sk_bp, acc_sk, cnt_sk);
                q4a_fitq_amd_dec ha{};
                ha.w          = w;
                ha.xq         = xq;
                ha.x_scale    = x_scale;
                ha.x_sum      = x_sum;
                ha.acc_i32    = acc_sk;
                ha.done_cnt   = cnt_sk;
                ha.sel        = a.sel;
                ha.groups     = grp_buf;
                ha.groups_cnt = grp_cnt;
                ha.y_moe      = y_dst;
                ha.ldy_moe    = 2 * nff;
                ha.t_off      = t0;
                ha.t_count    = tn;
                ha.k_il       = k_il;
                ha.lsel       = a.lsel;
                ha.ks         = ks_amd;
                ha.tc_cap     = tc_grp;
                ha.mode       = 1;
                ha.shared_x   = is_shared ? 1 : 0;
                q4g_fitq_amd_launch_slab128(s, ha, tc_grp, 0, (unsigned) n_slabs, (unsigned) ks_amd, (unsigned) slots);
                return;
            }
        }
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        // Prefer coalesced 64B cu_slab128 (with zero-memset pre-zeroed sk_view and warp-shuffle c0) for MoE
        // decode/verify (T <= min(8, caps->fitq_tc_min_t)): on sparse MoE (most experts have 1 slot) it avoids
        // uncoalesced MMA tile reads and wasted N-columns while remaining 0-bit identical to imma_mv and dp4a.
        const int32_t moe_tc_min_t = (caps != nullptr && caps->fitq_tc_min_t > 0)
                                         ? caps->fitq_tc_min_t
                                         : q4k_fitq_imma_mv_max_t;
        if (tn <= moe_tc_min_t && use_cu_dec && (rot_out <= 1 || rot_out == 128) && (w.n_out & 127) == 0 &&
            (K & 15) == 0) {
            const int32_t      eff_cu   = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
            const int32_t      n_slabs  = w.n_out / 128;
            const uint64_t     part_cap = (part_i32 != nullptr) ? ((uint64_t) ks * (uint64_t) slots * (uint64_t) proj_n) : 0ull;
            const uint64_t     grp_i32  = q4g_fitq_align4(((uint64_t) slots * sizeof(q4k_fitq_moe_grp) + 3ull) / 4ull);
            const bool         do_grp   = (tn >= 6 && slots <= q4k_fitq_moe_grp_max &&
                                           (int64_t) n_slabs * (int64_t) slots > (int64_t) eff_cu * 4 &&
                                           part_i32 != nullptr && part_cap >= grp_i32 + 16ull);
            const int32_t      tc_grp   = do_grp ? 2 : 1;
            q4k_fitq_moe_grp * grp_buf  = nullptr;
            int32_t *          grp_cnt  = nullptr;
            if (do_grp) {
                grp_buf = reinterpret_cast<q4k_fitq_moe_grp *>(part_i32);
                grp_cnt = part_i32 + grp_i32;
                q4a_fitq_moe_grp ga{};
                ga.sel        = a.sel;
                ga.experts    = w.experts;
                ga.groups     = grp_buf;
                ga.groups_cnt = grp_cnt;
                ga.t_off      = t0;
                ga.tn         = tn;
                ga.k_il       = k_il;
                ga.lsel       = a.lsel;
                ga.max_grp    = tc_grp;
                q4g_fitq_launch_moe_grp(s, ga, "fitq_moe_grp_up");
            }
            const bool need_sk = (sk_view.acc_i32 != nullptr) && (sk_view.max_tc >= tc_grp) &&
                                 ((int64_t) n_slabs * (int64_t) slots < (int64_t) eff_cu * 2);
            const int32_t ks_cu = need_sk ? q4k_fitq_cu_plan_ks(w.n_out, slots, K, caps, sk_view.cap_slabs) : 1;
            q4a_fitq_cu_dec ca{};
            ca.w          = w;
            ca.xq         = xq;
            ca.x_scale    = x_scale;
            ca.x_sum      = x_sum;
            ca.sel        = a.sel;
            ca.groups     = grp_buf;
            ca.groups_cnt = grp_cnt;
            ca.y_moe      = y_dst;
            ca.acc_i32    = sk_view.acc_i32;
            ca.done_cnt   = sk_view.done_cnt;
            ca.ldy_moe    = 2 * nff;
            ca.t_off      = t0;
            ca.t_count    = tn;
            ca.k_il       = k_il;
            ca.lsel       = a.lsel;
            ca.ks         = ks_cu;
            ca.mode       = 1;
            ca.shared_x   = is_shared ? 1 : 0;
            if (do_grp) {
                q4g_fitq_cu_launch_moe_grp(s, ca, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) slots);
            } else {
                q4g_fitq_cu_launch_slab128(s, ca, 1, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) slots);
            }
            return;
        }
#endif
#if Q4K_FITQ_IMMA_HOST_ENABLED
        if (q4g_fitq_has_imma(s, caps) && rot_out <= 128 && ((rot_out & (rot_out - 1)) == 0)) {
            const int32_t  n_slabs  = (w.n_out + 127) >> 7;
            const uint64_t part_cap = (part_i32 != nullptr) ? ((uint64_t) ks * (uint64_t) slots * (uint64_t) proj_n) : 0ull;
            uint64_t       pos_i32  = 0ull;
            q4k_imma_gtile * gtiles = nullptr;
            int32_t *        gnt    = nullptr;
            const uint64_t   gt_i32 = q4g_fitq_align4(((uint64_t) slots * sizeof(q4k_imma_gtile) + 3ull) / 4ull);
            if (tn > 1 && part_i32 != nullptr && part_cap >= gt_i32 + 16ull) {
                gtiles  = reinterpret_cast<q4k_imma_gtile *>(part_i32);
                gnt     = part_i32 + gt_i32;
                pos_i32 = gt_i32 + 4ull;
                q4a_fitq_imma_group ga{};
                ga.sel      = a.sel;
                ga.tiles    = gtiles;
                ga.n_tiles  = gnt;
                ga.t_off    = t0;
                ga.t_count  = tn;
                ga.k_il     = k_il;
                ga.lsel     = a.lsel;
                ga.shared_x = is_shared ? 1 : 0;
                q4g_fitq_launch_imma_group(s, ga, "fitq_imma_group_up");
            }
            const uint64_t rem_i32 = part_cap > pos_i32 ? (part_cap - pos_i32) : 0ull;
            int32_t *      tmp_i32 = (part_i32 != nullptr && rem_i32 > 0ull) ? (part_i32 + pos_i32) : nullptr;
            int32_t *      acc_p   = nullptr;
            uint32_t *     cnt_p   = nullptr;
            const int32_t  eff_ks =
                q4g_fitq_imma_prepare_splitk(s, w.n_out, slots, K, 1, caps, sk_view, tmp_i32, rem_i32, acc_p, cnt_p);
            q4a_fitq_imma_mv ia{};
            ia.w        = w;
            ia.xq       = xq;
            ia.x_scale  = x_scale;
            ia.x_sum    = x_sum;
            ia.sel      = a.sel;
            ia.gtiles   = gtiles;
            ia.gn_tiles = gnt;
            ia.y_moe    = y_dst;
            ia.acc_i32  = acc_p;
            ia.done_cnt = cnt_p;
            ia.ldy_moe  = 2 * nff;
            ia.t_off    = t0;
            ia.t_count  = tn;
            ia.k_il     = k_il;
            ia.lsel     = a.lsel;
            ia.ks       = eff_ks;
            ia.mode     = (gtiles != nullptr) ? 3 : 1;
            ia.shared_x = is_shared ? 1 : 0;
            q4g_fitq_launch_imma_mv(s, ia, 1, (unsigned) n_slabs, (unsigned) eff_ks, (unsigned) slots);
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
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    const bool hip_fuse_swiglu = q4g_fitq_amd_can_fuse_moe_swiglu(a, caps);
#else
    const bool hip_fuse_swiglu = false;
#endif
    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn    = std::min(max_t, a.T - t0);
        const int32_t slots = tn * k_il;
        q4g_fitq_bump bp{scratch, scratch_floats, work_base};
        int32_t *     xq       = bp.take<int32_t>((uint64_t) (tn * x_mult) * (uint64_t) (K / 4));
        float *       x_scale  = bp.take<float>((uint64_t) (tn * x_mult));
        int32_t *     x_sum    = bp.take<int32_t>((uint64_t) (tn * x_mult));
        float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) (tn * x_mult) * (uint64_t) K) : nullptr;
        float *       gu_tmp   = bp.take<float>((uint64_t) slots * (uint64_t) (2 * nff));
        int32_t *     part_i32 = bp.take<int32_t>((uint64_t) ks * (uint64_t) slots * (uint64_t) proj_n);
        float *       gu_dst   = hip_fuse_swiglu ? (a.act + (int64_t) t0 * (int64_t) a.k0 * (int64_t) a.lda) : gu_tmp;

        if (mr) {
            run_proj(a.gate_up, shared0, gu_dst, t0, tn, xq, x_scale, x_sum, xrot_tmp, part_i32);
        } else {
            run_proj(a.gate, shared0, gu_dst, t0, tn, xq, x_scale, x_sum, xrot_tmp, part_i32);
            run_proj(a.up, shared1, gu_dst + nff, t0, tn, xq, x_scale, x_sum, xrot_tmp, part_i32);
        }

        if (hip_fuse_swiglu) {
            continue;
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
                            const q4_gpu_caps * caps
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
                            , const float * hc_inj = nullptr
#endif
) {
    const int32_t  K        = a.n_ff;
    const int32_t  E        = a.n_embd;
    const int32_t  k_il     = a.k_il;
    const int32_t  rot_in   = a.down.fitq_rot_in > 1 ? a.down.fitq_rot_in : 1;
    const int32_t  rot_out  = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    const int32_t  blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t  n_blocks = E / blk_rows;
    const int32_t  n_strips = E / 16;
    const bool     big_k    = !q4g_fitq_rot_a8_fits_smem(K, caps);
    const auto     sk_view    = q4_fitq_carve_splitk(scratch, scratch_floats, caps);
    const uint64_t work_base  = sk_view.reserved_floats;
    const uint64_t work_cap   = scratch_floats > work_base ? (scratch_floats - work_base) : 0ull;
    const bool     use_cu_dec = q4g_fitq_has_cu_dec(caps);
    (void) use_cu_dec;
    const uint64_t act_per_t = (uint64_t) k_il * (q4g_fitq_align4((uint64_t) (K / 4)) +
                                                  (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    const uint64_t dn_per_t  = (uint64_t) k_il * q4g_fitq_align4((uint64_t) E);
    const uint64_t fixed_8   = 8ull * (act_per_t + dn_per_t) + 64ull;
    const uint64_t part_cap8 = work_cap > fixed_8 ? (work_cap - fixed_8) : 0ull;
    const int32_t  ks        = q4k_fitq_plan_ks(E, k_il, K, caps, part_cap8, 8 * k_il);
    const uint64_t need_1    = act_per_t + dn_per_t + (uint64_t) ks * (uint64_t) k_il * (uint64_t) E;
    if (scratch == nullptr || work_cap < need_1 + 64ull) {
        throw q4::error("q4g_fitq_moe_down_fast: insufficient FITQ device scratch");
    }
    const uint64_t grid_t_lim = std::max<uint64_t>(1ull, 65535ull / (uint64_t) std::max<int32_t>(k_il, 1));
    int32_t max_t = (int32_t) std::min<uint64_t>(grid_t_lim,
                                                 std::min<uint64_t>((uint64_t) a.T, (work_cap - 64ull) / need_1));
    if (max_t < 1) {
        max_t = 1;
    }

    const dim3 nt((unsigned) q4k_fitq_nt);
    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn    = std::min(max_t, a.T - t0);
        const int32_t slots = tn * k_il;
        q4g_fitq_bump bp{scratch, scratch_floats, work_base};
        int32_t *     xq       = bp.take<int32_t>((uint64_t) slots * (uint64_t) (K / 4));
        float *       x_scale  = bp.take<float>((uint64_t) slots);
        int32_t *     x_sum    = bp.take<int32_t>((uint64_t) slots);
        float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) slots * (uint64_t) K) : nullptr;
        float *       down_tmp = bp.take<float>((uint64_t) slots * (uint64_t) E);
        int32_t *     part_i32 = bp.take<int32_t>((uint64_t) ks * (uint64_t) slots * (uint64_t) E);

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        const bool hip_fuse_swiglu = q4g_fitq_amd_can_fuse_moe_swiglu(a, caps);
        bool       hip_done        = false;
        bool       hip_comb_done   = false;
        if (rot_out == 128 && (E & 127) == 0 && (K & 15) == 0) {
            const int32_t sched_cu     = (caps != nullptr && caps->sched_units() > 0) ? caps->sched_units() : 32;
            const size_t  hip_smem_lim = q4g_fitq_amd_smem_lim(caps);
            const int32_t n_slabs      = E / 128;
            const int32_t tot_slabs    = n_slabs * slots;
            if (tn < 5 && K == 512 && rot_in == 512 && hip_smem_lim >= q4k_fitq_amd_slab128_fused_lds(1, 512, 1)) {
                const bool can_fuse_comb =
                    (sk_view.done_cnt != nullptr && (int64_t) tn * (int64_t) n_slabs <= (int64_t) sk_view.cap_slabs);
                q4a_fitq_amd_dec ha{};
                ha.w           = a.down;
                ha.x_in        = a.act;
                ha.ldx_in      = a.lda;
                ha.k0_in       = a.k0;
                ha.done_cnt    = can_fuse_comb ? sk_view.done_cnt : nullptr;
                ha.sel         = a.sel;
                ha.y_moe       = down_tmp;
                ha.ldy_moe     = E;
                ha.t_off       = t0;
                ha.t_count     = tn;
                ha.k_il        = k_il;
                ha.lsel        = a.lsel;
                ha.ks          = 1;
                ha.tc_cap      = 1;
                ha.mode        = 1;
                ha.shared_x    = 0;
                if (can_fuse_comb) {
                    ha.comb_lane   = a.lane;
                    ha.comb_sh     = a.sh;
                    ha.comb_wts    = a.wts;
                    ha.comb_dst    = a.out;
                    ha.comb_lwt    = a.lwt;
                    ha.comb_ldlane = a.ldlane;
                    ha.comb_ldh    = a.ldh;
                    ha.comb_lddst  = a.ldo;
                    ha.comb_inj    = hc_inj != nullptr ? (hc_inj + (int64_t) t0 * 4) : nullptr;
                }
                q4g_fitq_amd_launch_slab128(s, ha, 1, 512, (unsigned) n_slabs, 1u, (unsigned) slots, hip_fuse_swiglu);
                hip_done      = true;
                hip_comb_done = can_fuse_comb;
            } else if (q4g_fitq_amd_can_fuse_rot(K, rot_in, tn, false)) {
                constexpr int32_t max_fused_wgs = 64;
                const int32_t     max_sl =
                    (sk_view.acc_i32 != nullptr && sk_view.max_tc >= 1) ? sk_view.cap_slabs : 65536;
                const int32_t     ks_plan = q4k_fitq_amd_plan_ks(E, slots, K, 1, caps, max_sl);
                if (ks_plan == 1 && tot_slabs <= max_fused_wgs) {
                    if (tot_slabs >= sched_cu && hip_smem_lim >= q4k_fitq_amd_dec512_fused_lds(1, K)) {
                        q4a_fitq_amd_dec ha{};
                        ha.w        = a.down;
                        ha.x_in     = a.act;
                        ha.ldx_in   = a.lda;
                        ha.k0_in    = a.k0;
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
                        q4g_fitq_amd_launch_dec512(s, ha, 1, K, (unsigned) n_slabs, (unsigned) slots);
                        hip_done = true;
                    } else if (hip_smem_lim >= q4k_fitq_amd_slab128_fused_lds(1, K, 1)) {
                        q4a_fitq_amd_dec ha{};
                        ha.w        = a.down;
                        ha.x_in     = a.act;
                        ha.ldx_in   = a.lda;
                        ha.k0_in    = a.k0;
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
                        q4g_fitq_amd_launch_slab128(s, ha, 1, K, (unsigned) n_slabs, 1u, (unsigned) slots);
                        hip_done = true;
                    }
                }
            }
        }
        if (!hip_done) {
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        bool cu_dn_done = false;
        if (tn == 1 && use_cu_dec && (rot_out <= 1 || rot_out == 128) && (E & 127) == 0 && (K & 15) == 0) {
            const int32_t eff_cu  = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
            const int32_t n_slabs = E / 128;
            const bool    need_sk = (sk_view.acc_i32 != nullptr) && ((int64_t) n_slabs * (int64_t) slots < (int64_t) eff_cu * 2);
            const int32_t ks_cu   = need_sk ? q4k_fitq_cu_plan_ks(E, slots, K, caps, sk_view.cap_slabs) : 1;
            const int32_t rot_k =
                q4g_fitq_cu_pick_rot_k(K, rot_in, (int64_t) n_slabs * (int64_t) ks_cu * (int64_t) slots, eff_cu, caps);
            if (rot_k > 0) {
                q4a_fitq_cu_dec ca{};
                ca.w        = a.down;
                ca.x_in     = a.act;
                ca.ldx_in   = a.lda;
                ca.k0_in    = a.k0;
                ca.sel      = a.sel;
                ca.y_moe    = down_tmp;
                ca.acc_i32  = sk_view.acc_i32;
                ca.done_cnt = sk_view.done_cnt;
                ca.ldy_moe  = E;
                ca.t_off    = t0;
                ca.t_count  = 1;
                ca.k_il     = k_il;
                ca.lsel     = a.lsel;
                ca.ks       = ks_cu;
                ca.mode     = 1;
                ca.shared_x = 0;
                q4g_fitq_cu_launch_slab128(s, ca, 1, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) slots, rot_k);
                cu_dn_done = true;
            }
        }
        if (!cu_dn_done) {
#endif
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
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (hip_fuse_swiglu) {
            const int32_t nw = q4k_fitq_amd_rot_nt / ((caps != nullptr && caps->warp > 0) ? caps->warp : 32);
            const unsigned gx = (unsigned) ((slots + nw - 1) / nw);
            Q4_LAUNCH(q4g_fitq_amd_rot512_swiglu_f32_entry, dim3(gx, 1u, 1u), dim3((unsigned) q4k_fitq_amd_rot_nt),
                      0u, s, ra);
            q4g_fitq_check_err("fitq_amd_rot512_swiglu_f32");
        } else
#endif
        {
            q4g_fitq_run_rot_a8(s, ra, rot_in, slots, (unsigned) slots, xrot_tmp, caps);
        }

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (rot_out == 128 && (E & 127) == 0 && (K & 15) == 0) {
            const int32_t  sched_cu     = (caps != nullptr && caps->sched_units() > 0) ? caps->sched_units() : 32;
            const size_t   hip_smem_lim = q4g_fitq_amd_smem_lim(caps);
            const int32_t  n_slabs      = E / 128;
            const uint64_t part_cap     = (part_i32 != nullptr) ? ((uint64_t) ks * (uint64_t) slots * (uint64_t) E) : 0ull;
            const uint64_t grp_i32      = q4g_fitq_align4(((uint64_t) slots * sizeof(q4k_fitq_moe_grp) + 3ull) / 4ull);
            bool           do_grp       = (tn >= 5 && slots <= q4k_fitq_moe_grp_max && part_i32 != nullptr && part_cap >= grp_i32 + 16ull);
            int32_t        tc_grp       = do_grp ? 8 : 1;
            if (do_grp && hip_smem_lim < q4k_fitq_amd_dec_lds(tc_grp)) {
                do_grp = false;
                tc_grp = 1;
            }
            const bool can_dec512 = (n_slabs * slots >= sched_cu && (K >> 4) >= 64 && hip_smem_lim >= q4k_fitq_amd_dec512_lds(tc_grp));
            const bool can_slab   = (hip_smem_lim >= q4k_fitq_amd_dec_lds(tc_grp));
            if (can_dec512 || can_slab) {
                q4k_fitq_moe_grp * grp_buf = nullptr;
                int32_t *          grp_cnt = nullptr;
                uint64_t           pos_i32 = 0ull;
                if (do_grp) {
                    grp_buf = reinterpret_cast<q4k_fitq_moe_grp *>(part_i32);
                    grp_cnt = part_i32 + grp_i32;
                    pos_i32 = grp_i32 + 4ull;
                    q4a_fitq_moe_grp ga{};
                    ga.sel        = a.sel;
                    ga.experts    = a.down.experts;
                    ga.groups     = grp_buf;
                    ga.groups_cnt = grp_cnt;
                    ga.t_off      = t0;
                    ga.tn         = tn;
                    ga.k_il       = k_il;
                    ga.lsel       = a.lsel;
                    ga.max_grp    = tc_grp;
                    q4g_fitq_launch_moe_grp(s, ga, "fitq_moe_grp_down");
                }
                if (can_dec512) {
                    q4a_fitq_amd_dec ha{};
                    ha.w          = a.down;
                    ha.xq         = xq;
                    ha.x_scale    = x_scale;
                    ha.x_sum      = x_sum;
                    ha.sel        = a.sel;
                    ha.groups     = grp_buf;
                    ha.groups_cnt = grp_cnt;
                    ha.y_moe      = down_tmp;
                    ha.ldy_moe    = E;
                    ha.t_off      = t0;
                    ha.t_count    = tn;
                    ha.k_il       = k_il;
                    ha.lsel       = a.lsel;
                    ha.ks         = 1;
                    ha.tc_cap     = tc_grp;
                    ha.mode       = 1;
                    ha.shared_x   = 0;
                    q4g_fitq_amd_launch_dec512(s, ha, tc_grp, 0, (unsigned) n_slabs, (unsigned) slots);
                    hip_done = true;
                } else {
                    q4g_fitq_bump sk_bp{reinterpret_cast<float *>(part_i32 + pos_i32),
                                        part_cap > pos_i32 ? (part_cap - pos_i32) : 0ull, 0};
                    int32_t *     acc_sk = nullptr;
                    uint32_t *    cnt_sk = nullptr;
                    const int32_t ks_amd =
                        q4g_fitq_amd_prepare_splitk(s, E, slots, K, tc_grp, 1, caps, sk_view, sk_bp, acc_sk, cnt_sk);
                    const bool can_fuse_comb =
                        (!do_grp && ks_amd == 1 && sk_view.done_cnt != nullptr &&
                         (int64_t) tn * (int64_t) n_slabs <= (int64_t) sk_view.cap_slabs);
                    q4a_fitq_amd_dec ha{};
                    ha.w          = a.down;
                    ha.xq         = xq;
                    ha.x_scale    = x_scale;
                    ha.x_sum      = x_sum;
                    ha.acc_i32    = acc_sk;
                    ha.done_cnt   = can_fuse_comb ? sk_view.done_cnt : cnt_sk;
                    ha.sel        = a.sel;
                    ha.groups     = grp_buf;
                    ha.groups_cnt = grp_cnt;
                    ha.y_moe      = down_tmp;
                    ha.ldy_moe    = E;
                    ha.t_off      = t0;
                    ha.t_count    = tn;
                    ha.k_il       = k_il;
                    ha.lsel       = a.lsel;
                    ha.ks         = ks_amd;
                    ha.tc_cap     = tc_grp;
                    ha.mode       = 1;
                    ha.shared_x   = 0;
                    if (can_fuse_comb) {
                        ha.comb_lane   = a.lane;
                        ha.comb_sh     = a.sh;
                        ha.comb_wts    = a.wts;
                        ha.comb_dst    = a.out;
                        ha.comb_lwt    = a.lwt;
                        ha.comb_ldlane = a.ldlane;
                        ha.comb_ldh    = a.ldh;
                        ha.comb_lddst  = a.ldo;
                        ha.comb_inj    = hc_inj != nullptr ? (hc_inj + (int64_t) t0 * 4) : nullptr;
                    }
                    q4g_fitq_amd_launch_slab128(s, ha, tc_grp, 0, (unsigned) n_slabs, (unsigned) ks_amd, (unsigned) slots);
                    hip_done      = true;
                    hip_comb_done = can_fuse_comb;
                }
            }
        }
        }
        if (!hip_done)
#endif
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        const int32_t dn_tc_min_t = (caps != nullptr && caps->fitq_tc_min_t > 0)
                                        ? caps->fitq_tc_min_t
                                        : q4k_fitq_imma_mv_max_t;
        if (tn <= dn_tc_min_t && use_cu_dec && (rot_out <= 1 || rot_out == 128) && (E & 127) == 0 && (K & 15) == 0) {
            const int32_t      eff_cu   = (caps != nullptr && caps->n_cu > 0) ? caps->n_cu : 32;
            const int32_t      n_slabs  = E / 128;
            const uint64_t     part_cap = (part_i32 != nullptr) ? ((uint64_t) ks * (uint64_t) slots * (uint64_t) E) : 0ull;
            const uint64_t     grp_i32  = q4g_fitq_align4(((uint64_t) slots * sizeof(q4k_fitq_moe_grp) + 3ull) / 4ull);
            const bool         do_grp   = (tn >= 8 && slots <= q4k_fitq_moe_grp_max &&
                                           (int64_t) n_slabs * (int64_t) slots > (int64_t) eff_cu * 4 &&
                                           part_i32 != nullptr && part_cap >= grp_i32 + 16ull);
            const int32_t      tc_grp   = do_grp ? 2 : 1;
            q4k_fitq_moe_grp * grp_buf  = nullptr;
            int32_t *          grp_cnt  = nullptr;
            if (do_grp) {
                grp_buf = reinterpret_cast<q4k_fitq_moe_grp *>(part_i32);
                grp_cnt = part_i32 + grp_i32;
                q4a_fitq_moe_grp ga{};
                ga.sel        = a.sel;
                ga.experts    = a.down.experts;
                ga.groups     = grp_buf;
                ga.groups_cnt = grp_cnt;
                ga.t_off      = t0;
                ga.tn         = tn;
                ga.k_il       = k_il;
                ga.lsel       = a.lsel;
                ga.max_grp    = tc_grp;
                q4g_fitq_launch_moe_grp(s, ga, "fitq_moe_grp_down");
            }
            const bool need_sk = (sk_view.acc_i32 != nullptr) && (sk_view.max_tc >= tc_grp) &&
                                 ((int64_t) n_slabs * (int64_t) slots < (int64_t) eff_cu * 2);
            const int32_t ks_cu = need_sk ? q4k_fitq_cu_plan_ks(E, slots, K, caps, sk_view.cap_slabs) : 1;
            q4a_fitq_cu_dec ca{};
            ca.w          = a.down;
            ca.xq         = xq;
            ca.x_scale    = x_scale;
            ca.x_sum      = x_sum;
            ca.sel        = a.sel;
            ca.groups     = grp_buf;
            ca.groups_cnt = grp_cnt;
            ca.y_moe      = down_tmp;
            ca.acc_i32    = sk_view.acc_i32;
            ca.done_cnt   = sk_view.done_cnt;
            ca.ldy_moe    = E;
            ca.t_off      = t0;
            ca.t_count    = tn;
            ca.k_il       = k_il;
            ca.lsel       = a.lsel;
            ca.ks         = ks_cu;
            ca.mode       = 1;
            ca.shared_x   = 0;
            if (do_grp) {
                q4g_fitq_cu_launch_moe_grp(s, ca, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) slots);
            } else {
                q4g_fitq_cu_launch_slab128(s, ca, 1, (unsigned) n_slabs, (unsigned) ks_cu, (unsigned) slots);
            }
        } else
#endif
#if Q4K_FITQ_IMMA_HOST_ENABLED
        if (q4g_fitq_has_imma(s, caps) && rot_out <= 128 && ((rot_out & (rot_out - 1)) == 0)) {
            const int32_t    n_slabs  = (E + 127) >> 7;
            const uint64_t   part_cap = (part_i32 != nullptr) ? ((uint64_t) ks * (uint64_t) slots * (uint64_t) E) : 0ull;
            uint64_t         pos_i32  = 0ull;
            q4k_imma_gtile * gtiles   = nullptr;
            int32_t *        gnt      = nullptr;
            const uint64_t   gt_i32   = q4g_fitq_align4(((uint64_t) slots * sizeof(q4k_imma_gtile) + 3ull) / 4ull);
            if (tn > 1 && part_i32 != nullptr && part_cap >= gt_i32 + 16ull) {
                gtiles  = reinterpret_cast<q4k_imma_gtile *>(part_i32);
                gnt     = part_i32 + gt_i32;
                pos_i32 = gt_i32 + 4ull;
                q4a_fitq_imma_group ga{};
                ga.sel      = a.sel;
                ga.tiles    = gtiles;
                ga.n_tiles  = gnt;
                ga.t_off    = t0;
                ga.t_count  = tn;
                ga.k_il     = k_il;
                ga.lsel     = a.lsel;
                ga.shared_x = 0;
                q4g_fitq_launch_imma_group(s, ga, "fitq_imma_group_down");
            }
            const uint64_t rem_i32 = part_cap > pos_i32 ? (part_cap - pos_i32) : 0ull;
            int32_t *      tmp_i32 = (part_i32 != nullptr && rem_i32 > 0ull) ? (part_i32 + pos_i32) : nullptr;
            int32_t *      acc_p   = nullptr;
            uint32_t *     cnt_p   = nullptr;
            const int32_t  eff_ks =
                q4g_fitq_imma_prepare_splitk(s, E, slots, K, 1, caps, sk_view, tmp_i32, rem_i32, acc_p, cnt_p);
            q4a_fitq_imma_mv ia{};
            ia.w        = a.down;
            ia.xq       = xq;
            ia.x_scale  = x_scale;
            ia.x_sum    = x_sum;
            ia.sel      = a.sel;
            ia.gtiles   = gtiles;
            ia.gn_tiles = gnt;
            ia.y_moe    = down_tmp;
            ia.acc_i32  = acc_p;
            ia.done_cnt = cnt_p;
            ia.ldy_moe  = E;
            ia.t_off    = t0;
            ia.t_count  = tn;
            ia.k_il     = k_il;
            ia.lsel     = a.lsel;
            ia.ks       = eff_ks;
            ia.mode     = (gtiles != nullptr) ? 3 : 1;
            ia.shared_x = 0;
            q4g_fitq_launch_imma_mv(s, ia, 1, (unsigned) n_slabs, (unsigned) eff_ks, (unsigned) slots);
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
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
        }
#endif

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        if (hip_comb_done) {
            continue;
        }
#endif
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
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
        pa.hc_inj  = hc_inj != nullptr ? (hc_inj + (int64_t) t0 * 4) : nullptr;
#endif
        const unsigned cgx = (unsigned) ((E + q4k_fitq_nt - 1) / q4k_fitq_nt);
        Q4_LAUNCH(q4g_fitq_moe_down_comb_entry, dim3(cgx, (unsigned) tn, 1u), nt, 0, s, pa);
        q4g_fitq_check_err("fitq_moe_down_comb_fast");
    }
}

}  // namespace

void q4g_fitq_mm_fast_swiglu_bf16(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                                  const q4_gpu_caps * caps, int32_t tile_max) {
    q4g_fitq_check_w(a.w, "q4g_fitq_mm_fast_swiglu_bf16");
    q4g_fitq_mm_fast(s, a, scratch, scratch_floats, caps, true, tile_max);
}

bool q4g_fitq_v70_tile128_ok(const q4a_moe & a, const q4_gpu_caps * caps) {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (caps == nullptr || caps->cc != 70 || !q4g_fitq_tc_v70_capable_cur()) {
        return false;
    }
    if (!q4a_moe_merged(a) || a.gate_up.type != q4::T_FITQ || a.gate_up.fitq == nullptr ||
        a.gate_up.fitq_shared_in == 0 || a.down.type != q4::T_FITQ || a.down.fitq == nullptr ||
        a.T < 256 || a.k0 <= 0 || a.k0 != a.k_il || (int64_t) a.T * (int64_t) a.k_il > 65535 ||
        a.n_ff != 512 || a.down.fitq_rot_in != 512 || a.n_tiles <= 0) {
        return false;
    }
    const int32_t N       = a.gate_up.n_out;
    const int32_t K       = a.gate_up.n_in;
    const int32_t rot_out = a.gate_up.fitq_rot_out > 1 ? a.gate_up.fitq_rot_out : 1;
    const int32_t d_rot   = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    return N == 2 * a.n_ff && (N & 127) == 0 && (K & 15) == 0 && (rot_out <= 1 || rot_out == 128) &&
           (a.down.n_out & 127) == 0 && (d_rot <= 1 || d_rot == 128);
#else
    (void) a;
    (void) caps;
    return false;
#endif
}

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
// q4g_head.cu: row_top over logits rows, and its stage 2 alone over stage-1 lists (Path C's top_pick writes them)
void q4g_row_top(q4g_stream_t s, const float * logits, int32_t n_rows, int32_t n_vocab, int32_t k, void * scratch,
                 void * out_dev);
void q4g_row_top_merge(q4g_stream_t s, int32_t n_rows, int32_t k, const void * lists, void * out_dev);

// top_k > 0: the step's exact top-k lists into top_out (row_top's output layout) instead of full logits (Path C),
// or, when Path C does not take the call, Path A's logits and row_top over them.
void q4g_fitq_mm_bp4_hip(q4g_stream_t s, const q4a_mm & a, float * scratch, uint64_t scratch_floats,
                         const q4_gpu_caps * caps, int32_t full_n_out, float max_lo_n2, void * ctrl_dev,
                         bool do_argmax, bool hi4_only, int32_t top_k, void * top_lists, void * top_cand,
                         int32_t top_cap, void * top_out) {
    q4g_fitq_check_w(a.w, "q4g_fitq_mm_bp4_hip");
    if (a.T <= 0 || a.w.n_out <= 0) {
        return;
    }
    const int32_t  K        = a.w.n_in;
    const int32_t  N        = a.w.n_out;
    const int32_t  rot_in   = a.w.fitq_rot_in > 1 ? a.w.fitq_rot_in : 1;
    const uint64_t sk_off   = (scratch_floats > q4_fitq_splitk_floats(caps)) ? q4_fitq_splitk_floats(caps) : 0ull;
    float *        work     = scratch != nullptr ? (scratch + sk_off) : nullptr;
    const uint64_t wcap     = scratch_floats > sk_off ? (scratch_floats - sk_off) : 0ull;
    const bool     big_k    = !q4g_fitq_rot_a8_fits_smem(K, caps);
    const uint64_t per_t    = q4_fitq_fast_act_per_row(K) + (big_k ? (uint64_t) K : 0ull) + 16ull;
    if (work == nullptr || wcap < per_t) {
        throw q4::error("q4g_fitq_mm_bp4_hip: insufficient FITQ device scratch");
    }
    const bool use_am = do_argmax && ctrl_dev != nullptr && a.T <= q4_bp4_max_t && a.cols == nullptr &&
                        a.tiles == nullptr && a.epi == q4_epi_none && (uint64_t) a.T * per_t <= wcap;
    const bool top_req = top_k > 0 && top_out != nullptr;
    if (top_req && (top_k > Q4A_ROW_K || top_lists == nullptr || hi4_only || do_argmax)) {
        throw q4::error("q4g_fitq_mm_bp4_hip: bad top-k request (k " + std::to_string(top_k) + ")");
    }
    const bool use_top = top_req && ctrl_dev != nullptr && top_cand != nullptr && top_cap > 0 &&
                         a.T <= q4_bp4_max_t && a.cols == nullptr && a.tiles == nullptr && a.epi == q4_epi_none &&
                         (uint64_t) a.T * per_t <= wcap && (full_n_out <= 0 || full_n_out == N) && a.ldy == N &&
                         (int64_t) N <= 8ll * Q4A_ROW_NB * q4g_bp4_top_nt && N % 32 == 0;
    const int32_t max_t = (use_am || use_top) ? a.T : (int32_t) std::min<uint64_t>((uint64_t) a.T, std::max<uint64_t>(1ull, wcap / per_t));
    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn = std::min(max_t, a.T - t0);
        q4g_fitq_bump bp{work, wcap, 0};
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

        const int32_t tc = (tn <= 1) ? 1 : (tn <= 2 ? 2 : (tn <= 4 ? 4 : 8));
        q4a_fitq_amd_bp4 ba{};
        ba.mm         = a;
        ba.xq         = xq;
        ba.x_scale    = x_scale;
        ba.x_sum      = x_sum;
        ba.dot_hi_buf = reinterpret_cast<int32_t *>(a.y);
        ba.ctrl       = static_cast<q4_bp4_ctrl *>(ctrl_dev);
        ba.t_off      = t0;
        ba.t_count    = tn;
        ba.full_n_out = full_n_out > 0 ? full_n_out : N;
        ba.max_lo_n2  = max_lo_n2;

        if (use_am) {
            Q4_LAUNCH(q4g_fitq_amd_bp4_prep_entry, dim3((unsigned) tn, 1u, 1u),
                      dim3((unsigned) q4k_fitq_amd_dec_nt), 8u * sizeof(int32_t), s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_prep");
            q4g_fitq_amd_launch_bp4_stage1(s, ba, tc, (unsigned) ((N + 31) / 32), (unsigned) ((tn + tc - 1) / tc));
            Q4_LAUNCH(q4g_fitq_amd_bp4_seed_entry, dim3((unsigned) tn, 1u, 1u), dim3(64u), 2u * sizeof(int32_t), s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_seed");
            Q4_LAUNCH(q4g_fitq_amd_bp4_stage2_entry, dim3(64u, (unsigned) tn, 1u),
                      dim3((unsigned) q4k_fitq_amd_dec_nt), 0, s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_stage2");
            Q4_LAUNCH(q4g_fitq_amd_bp4_fin_entry, dim3(1u, 1u, 1u), dim3(32u), 0, s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_fin");
        } else if (use_top) {
            ba.top_lists = static_cast<q4a_top *>(top_lists);
            ba.top_cand  = static_cast<q4a_top *>(top_cand);
            ba.top_k     = top_k;
            ba.top_cap   = top_cap;
            Q4_LAUNCH(q4g_fitq_amd_bp4_prep_entry, dim3((unsigned) tn, 1u, 1u),
                      dim3((unsigned) q4k_fitq_amd_dec_nt), 8u * sizeof(int32_t), s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_prep");
            q4g_fitq_amd_launch_bp4_stage1(s, ba, tc, (unsigned) ((N + 31) / 32), (unsigned) ((tn + tc - 1) / tc));
            Q4_LAUNCH(q4g_fitq_amd_bp4_top_seed1_entry, dim3((unsigned) Q4A_ROW_NB, (unsigned) tn, 1u),
                      dim3((unsigned) q4g_bp4_top_nt), (q4g_bp4_top_nt / 16) * sizeof(uint64_t), s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_top_seed1");
            Q4_LAUNCH(q4g_fitq_amd_bp4_top_seed2_entry, dim3((unsigned) tn, 1u, 1u),
                      dim3((unsigned) q4k_fitq_amd_dec_nt),
                      (q4k_fitq_amd_dec_nt / 16) * sizeof(uint64_t) + 2u * Q4A_ROW_K * sizeof(int32_t), s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_top_seed2");
            Q4_LAUNCH(q4g_fitq_amd_bp4_top_stage2_entry, dim3(64u, (unsigned) tn, 1u),
                      dim3((unsigned) q4k_fitq_amd_dec_nt), 0, s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_top_stage2");
            Q4_LAUNCH(q4g_fitq_amd_bp4_top_fix_entry, dim3(64u, (unsigned) tn, 1u),
                      dim3((unsigned) q4k_fitq_amd_dec_nt), 0, s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_top_fix");
            Q4_LAUNCH(q4g_fitq_amd_bp4_top_pick_entry, dim3((unsigned) Q4A_ROW_NB, (unsigned) tn, 1u),
                      dim3((unsigned) q4g_bp4_top_nt), (q4g_bp4_top_nt / 16) * sizeof(uint64_t), s, ba);
            q4g_fitq_check_err("fitq_amd_bp4_top_pick");
            q4g_row_top_merge(s, tn, top_k, top_lists, top_out);
        } else if (hi4_only) {
            q4g_fitq_amd_launch_bp4_hi4(s, ba, tc, (unsigned) ((N + 31) / 32), (unsigned) ((tn + tc - 1) / tc));
        } else {
            q4g_fitq_amd_launch_bp4_full(s, ba, tc, (unsigned) ((N + 31) / 32), (unsigned) ((tn + tc - 1) / tc));
        }
    }
    if (top_req && !use_top) {
        if (a.cols != nullptr || a.ldy != N) {
            throw q4::error("q4g_fitq_mm_bp4_hip: a top-k request needs contiguous logits rows");
        }
        q4g_row_top(s, a.y, a.T, N, top_k, top_lists, top_out);
    }
}
#endif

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

    const uint64_t sk_off = (scratch_floats > q4_fitq_splitk_floats(caps)) ? q4_fitq_splitk_floats(caps) : 0ull;
    float *        work   = scratch != nullptr ? (scratch + sk_off) : nullptr;
    const uint64_t wcap   = scratch_floats > sk_off ? (scratch_floats - sk_off) : 0ull;

    if (a.tiles == nullptr) {
        if (work == nullptr || wcap < (uint64_t) K) {
            throw q4::error("q4g_fitq_mm: insufficient FITQ device scratch");
        }
        const int32_t max_t = (int32_t) std::min<uint64_t>((uint64_t) a.T, wcap / (uint64_t) K);
        for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
            const int32_t tn = std::min(max_t, a.T - t0);
            const int32_t tc = q4k_fitq_pick_tc(n_blocks, tn, blk_rows, caps);

            q4a_fitq_rot ra{};
            ra.x      = a.x;
            ra.y      = work;
            ra.fitq   = a.w.fitq;
            ra.cols   = a.cols;
            ra.K      = K;
            ra.ldx    = a.ldx;
            ra.T      = tn;
            ra.t0     = t0;
            ra.rot_in = rot_in;
            ra.mode   = 0;
            q4g_fitq_launch_rot_in(s, ra, tn, (unsigned) tn, caps, "fitq_rot_in");

            q4a_fitq_mm ma{};
            ma.mm       = a;
            ma.xrot     = work;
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
    if (work == nullptr || wcap < tile_floats) {
        throw q4::error("q4g_fitq_mm: insufficient FITQ device scratch for grouped prefill");
    }
    const int32_t max_bt = (int32_t) std::min<uint64_t>((uint64_t) a.n_tiles, wcap / tile_floats);
    const int32_t tc     = q4k_fitq_pick_tc(n_blocks, 8, blk_rows, caps);
    const size_t  mm_lds = q4k_fitq_mm_lds(tc, blk_rows);

    for (int32_t t0 = 0; t0 < a.n_tiles; t0 += max_bt) {
        const int32_t bt = std::min(max_bt, a.n_tiles - t0);

        q4a_fitq_rot ra{};
        ra.x      = a.x;
        ra.y      = work;
        ra.fitq   = a.w.fitq;
        ra.cols   = a.cols;
        ra.tiles  = a.tiles;
        ra.K      = K;
        ra.ldx    = a.ldx;
        ra.T      = bt;
        ra.t0     = t0;
        ra.rot_in = rot_in;
        ra.mode   = 2;
        q4g_fitq_launch_rot_in(s, ra, bt * 64, (unsigned) bt, caps, "fitq_rot_in_grouped");

        q4a_fitq_mm ma{};
        ma.mm       = a;
        ma.xrot     = work;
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
    const uint64_t sk_off   = (scratch_floats > q4_fitq_splitk_floats(caps)) ? q4_fitq_splitk_floats(caps) : 0ull;
    float *        work     = scratch != nullptr ? (scratch + sk_off) : nullptr;
    const uint64_t wcap     = scratch_floats > sk_off ? (scratch_floats - sk_off) : 0ull;
    const int32_t  K        = a.n_embd;
    const int32_t  nff      = a.n_ff;
    const int32_t  k_il     = a.k_il;
    const bool     shared0  = (w0.fitq_shared_in != 0);
    const bool     shared1  = (!mr && a.up.fitq_shared_in != 0);
    const uint64_t x_per_t  = (uint64_t) (mr ? (shared0 ? 1 : k_il) : ((!shared0 || !shared1) ? k_il : 1)) * (uint64_t) K;
    const uint64_t gu_per_t = (uint64_t) k_il * (uint64_t) (2 * nff);
    const uint64_t need_1   = x_per_t + gu_per_t;
    if (work == nullptr || wcap < need_1) {
        throw q4::error("q4g_fitq_moe_up: insufficient FITQ device scratch");
    }
    const uint64_t grid_t_lim = std::max<uint64_t>(1ull, 65535ull / (uint64_t) std::max<int32_t>(k_il, 1));
    const int32_t  max_t      = (int32_t) std::min<uint64_t>(grid_t_lim, std::min<uint64_t>((uint64_t) a.T, wcap / need_1));
    const dim3    nt((unsigned) q4k_fitq_nt);

    auto run_proj = [&](const q4_wdesc & w, bool is_shared, float * xrot, float * y_dst, int32_t t0, int32_t tn) {
        const int32_t rot_in   = w.fitq_rot_in > 1 ? w.fitq_rot_in : 1;
        const int32_t rot_out  = w.fitq_rot_out > 1 ? w.fitq_rot_out : 1;
        const int32_t blk_rows = rot_out > 16 ? rot_out : 16;
        const int32_t n_blocks = w.n_out / blk_rows;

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
        const int32_t  r_rows = is_shared ? tn : tn * k_il;
        q4g_fitq_launch_rot_in(s, ra, r_rows, (unsigned) r_rows, caps, "fitq_moe_up_rot");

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
        float *       xrot   = work;
        float *       gu_tmp = work + (uint64_t) tn * x_per_t;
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
    const uint64_t sk_off   = (scratch_floats > q4_fitq_splitk_floats(caps)) ? q4_fitq_splitk_floats(caps) : 0ull;
    float *        work     = scratch != nullptr ? (scratch + sk_off) : nullptr;
    const uint64_t wcap     = scratch_floats > sk_off ? (scratch_floats - sk_off) : 0ull;
    const int32_t  K        = a.n_ff;
    const int32_t  E        = a.n_embd;
    const int32_t  k_il     = a.k_il;
    const int32_t  rot_in   = a.down.fitq_rot_in > 1 ? a.down.fitq_rot_in : 1;
    const int32_t  rot_out  = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    const int32_t  blk_rows = rot_out > 16 ? rot_out : 16;
    const int32_t  n_blocks = E / blk_rows;
    const uint64_t x_per_t  = (uint64_t) k_il * (uint64_t) K;
    const uint64_t d_per_t  = (uint64_t) k_il * (uint64_t) E;
    const uint64_t need_1   = x_per_t + d_per_t;
    if (work == nullptr || wcap < need_1) {
        throw q4::error("q4g_fitq_moe_down: insufficient FITQ device scratch");
    }
    const uint64_t grid_t_lim = std::max<uint64_t>(1ull, 65535ull / (uint64_t) std::max<int32_t>(k_il, 1));
    const int32_t  max_t      = (int32_t) std::min<uint64_t>(grid_t_lim, std::min<uint64_t>((uint64_t) a.T, wcap / need_1));
    const dim3    nt((unsigned) q4k_fitq_nt);

    for (int32_t t0 = 0; t0 < a.T; t0 += max_t) {
        const int32_t tn       = std::min(max_t, a.T - t0);
        float *       xrot     = work;
        float *       down_tmp = work + (uint64_t) tn * x_per_t;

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
        q4g_fitq_launch_rot_in(s, ra, tn * k_il, (unsigned) (tn * k_il), caps, "fitq_moe_down_rot");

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

#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
bool q4g_fitq_moe_down_hc(q4g_stream_t s, const q4a_moe & a, const float * hc_inj, float * scratch,
                          uint64_t scratch_floats, const q4_gpu_caps * caps, bool fast) {
    if (!fast || hc_inj == nullptr) {
        return false;
    }
    if (a.T <= 0 || a.k_il <= 0 || a.n_embd <= 0) {
        return true;
    }
    q4g_fitq_check_w(a.down, "q4g_fitq_moe_down_hc");
    q4g_fitq_moe_down_fast(s, a, scratch, scratch_floats, caps, hc_inj);
    return true;
}
#endif

// Fast shared-input grouped MoE gate_up prefill: rotates the T unique tokens ONCE instead of T * k_il slots
// (skipping q4fb_moe_x 8x copy and 7/8 of rot_a8; keeps xq L2-resident across all tiles).
// On CUDA Volta (sm_70) this also runs in-place SwiGLU; on HIP the caller runs q4g_elem(q4_elem_swiglu).
bool q4g_fitq_moe_pf_up(q4g_stream_t s, const q4a_moe & a, float * scratch, uint64_t scratch_floats,
                        const q4_gpu_caps * caps, bool fast, bool bf16_out) {
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    if (!fast || !q4a_moe_merged(a) || a.gate_up.type != q4::T_FITQ || a.gate_up.fitq == nullptr ||
        a.gate_up.fitq_shared_in == 0 || a.T <= 0 || a.k0 <= 0 || a.k0 != a.k_il || a.n_tiles <= 0 ||
        a.tiles == nullptr || a.bucket == nullptr) {
        return false;
    }
    if (bf16_out) {
        // Ensure the matching down pass can consume compact BF16 [gate | up] via fused SwiGLU rotation.
        if (a.down.type != q4::T_FITQ || a.down.fitq == nullptr || a.n_ff <= 0 || (a.n_ff & 15) != 0 ||
            a.n_ff > q4k_fitq_a8_max_fused_k || !q4g_fitq_rot_a8_fits_smem(a.n_ff, caps)) {
            return false;
        }
    }
    const q4_wdesc & w       = a.gate_up;
    const int32_t    K       = w.n_in;
    const int32_t    N       = w.n_out;
    const int32_t    rot_in  = w.fitq_rot_in > 1 ? w.fitq_rot_in : 1;
#    if defined(Q4_GPU_CUDA)
    if ((int64_t) a.T * (int64_t) a.k_il > 65535) {
        return false;
    }
    const int32_t nff     = a.n_ff;
    const int32_t rot_out = w.fitq_rot_out > 1 ? w.fitq_rot_out : 1;
#        if Q4K_FITQ_IMMA_HOST_ENABLED
    const bool use_imma_pf = q4g_fitq_has_imma(s, caps) && N == 2 * nff && (K & 15) == 0 && rot_out <= 128 &&
                             ((rot_out & (rot_out - 1)) == 0);
#        else
    const bool use_imma_pf = false;
#        endif
    bool use_v70_f32_swiglu = false;
    if (!use_imma_pf) {
        if (!q4g_fitq_tc_v70_capable_cur()) {
            return false;
        }
        if (N != 2 * nff || (N & 127) != 0 || (K & 15) != 0 || !(rot_out <= 1 || rot_out == 128)) {
            return false;
        }
        if (bf16_out) {
            if (nff != 512 || a.down.fitq_rot_in != 512 || a.down.type != q4::T_FITQ) {
                return false;
            }
            use_v70_f32_swiglu = true;
        }
    }
#    else
    const bool use_v70_f32_swiglu = false;
    if (!q4g_fitq_has_mma_amd() || q4g_fitq_amd_smem_lim(caps) < q4k_fitq_mma_amd_slab128_lds() ||
        w.fitq_rot_out != 128 || (N & 127) != 0 || (K & 63) != 0) {
        return false;
    }
#    endif
    const bool     big_k     = !q4g_fitq_rot_a8_fits_smem(K, caps);
    const auto     sk_view   = q4_fitq_carve_splitk(scratch, scratch_floats, caps);
    const uint64_t work_base = sk_view.reserved_floats;
    const uint64_t work_cap  = scratch_floats > work_base ? (scratch_floats - work_base) : 0ull;
    const uint64_t act_need  = (uint64_t) a.T * (q4g_fitq_align4((uint64_t) (K / 4)) +
                                                 (big_k ? q4g_fitq_align4((uint64_t) K) : 0ull) + 8ull);
    const int32_t  n_m       = (N + 127) >> 7;
    if (scratch == nullptr || work_cap < act_need + 64ull) {
        return false;
    }
    q4g_fitq_bump bp{scratch, scratch_floats, work_base};
    int32_t *     xq       = bp.take<int32_t>((uint64_t) a.T * (uint64_t) (K / 4));
    float *       x_scale  = bp.take<float>((uint64_t) a.T);
    int32_t *     x_sum    = bp.take<int32_t>((uint64_t) a.T);
    float *       xrot_tmp = big_k ? bp.take<float>((uint64_t) a.T * (uint64_t) K) : nullptr;
    if (xq == nullptr || x_scale == nullptr || x_sum == nullptr || (big_k && xrot_tmp == nullptr)) {
        return false;
    }

    q4a_fitq_rot_a8 ra{};
    ra.x       = a.cur;
    ra.xq      = xq;
    ra.x_scale = x_scale;
    ra.x_sum   = x_sum;
    ra.xh      = nullptr;
    ra.fitq    = w.fitq;
    ra.cols    = nullptr;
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
    mm.epi     = (bf16_out && !use_v70_f32_swiglu) ? q4_epi_bf16 : q4_epi_none;
    mm.cols    = a.bucket;
    mm.tiles   = a.tiles;
    mm.n_tiles = a.n_tiles;

#    if defined(Q4_GPU_CUDA)
    const bool    v70_t128    = use_v70_f32_swiglu && q4g_fitq_v70_tile128_ok(a, caps);
    const int32_t n_tiles_run = v70_t128 ? std::min<int32_t>(a.n_tiles, a.n_expert + (a.T * a.k_il) / 128) : a.n_tiles;
    for (int32_t t0 = 0; t0 < n_tiles_run; t0 += 65535) {
        const int32_t bt = std::min<int32_t>(65535, n_tiles_run - t0);
#        if Q4K_FITQ_IMMA_HOST_ENABLED
        if (use_imma_pf) {
            q4a_fitq_imma_gemm ga{};
            ga.mm      = mm;
            ga.xq      = xq;
            ga.x_scale = x_scale;
            ga.x_sum   = x_sum;
            ga.t_off   = t0;
            ga.t_count = bt;
            ga.grouped = 1;
            ga.k0_div  = a.k0;
            q4g_fitq_launch_imma_gemm(s, ga, 64, dim3((unsigned) n_m, (unsigned) bt, 1u));
            continue;
        }
#        endif
        q4a_fitq_tc_f16 ta{};
        ta.mm         = mm;
        ta.xq         = xq;
        ta.x_scale    = x_scale;
        ta.x_sum      = x_sum;
        ta.t_off      = t0;
        ta.t_count    = bt;
        ta.grouped    = 1;
        ta.direct_out = 1;
        ta.k0_div     = a.k0;
        ta.m_count    = v70_t128 ? 128 : 0;
        q4g_fitq_launch_tc_v70_bn64(s, ta, dim3((unsigned) n_m, (unsigned) bt, 1u));
        q4g_fitq_check_err("fitq_tc_v70_moe_pf_up");
    }

    if (!bf16_out) {
        q4a_fitq_moe_post pa{};
        pa.src     = a.act;
        pa.dst     = a.act;
        pa.experts = w.experts;
        pa.sel     = a.sel;
        pa.t0      = 0;
        pa.t_chunk = a.T;
        pa.k0      = a.k0;
        pa.k_il    = a.k_il;
        pa.lsel    = a.lsel;
        pa.ldsrc   = a.lda;
        pa.lddst   = a.lda;
        pa.n       = nff;
        const unsigned sgx = (unsigned) ((nff + q4k_fitq_nt - 1) / q4k_fitq_nt);
        Q4_LAUNCH(q4g_fitq_moe_swiglu_entry, dim3(sgx, (unsigned) (a.T * a.k_il), 1u), dim3((unsigned) q4k_fitq_nt), 0,
                  s, pa);
        q4g_fitq_check_err("fitq_moe_pf_swiglu");
    }
#    else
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
    Q4_LAUNCH(q4g_fitq_mma_amd_slab128_entry, dim3((unsigned) n_m, (unsigned) a.n_tiles, 1u),
              dim3((unsigned) q4k_fitq_amd_nt), q4k_fitq_mma_amd_slab128_lds(), s, ha);
    q4g_fitq_check_err("fitq_mma_amd_moe_pf_up");
#    endif
    return true;
#else
    (void) s;
    (void) a;
    (void) scratch;
    (void) scratch_floats;
    (void) caps;
    (void) fast;
    (void) bf16_out;
    return false;
#endif
}

bool q4g_fitq_moe_pf_down_can_bf16(const q4a_moe & a, const q4_gpu_caps * caps) {
#if (defined(Q4_GPU_CUDA) || defined(Q4_GPU_HIP)) && !defined(Q4_GPU_EMU)
    const int32_t N       = a.down.n_out;
    const int32_t K       = a.down.n_in;
    const int32_t rot_out = a.down.fitq_rot_out > 1 ? a.down.fitq_rot_out : 1;
    if (a.down.type != q4::T_FITQ || a.down.fitq == nullptr || N <= 0 || K <= 0 || (N & 15) != 0 || (K & 15) != 0) {
        return false;
    }
#    if defined(Q4_GPU_CUDA)
    if (caps != nullptr && caps->cc == 70) {
        return false;
    }
    return rot_out <= 1 || (rot_out == 128 && (N & 127) == 0);
#    else
    if (q4g_fitq_has_mma_amd() && (K & 63) == 0) {
        if (rot_out == 128 && (N & 127) == 0 && q4g_fitq_amd_smem_lim(caps) >= q4k_fitq_mma_amd_slab128_lds()) {
            return true;
        }
        if (rot_out <= 1) {
            return true;
        }
    }
    return false;
#    endif
#else
    (void) a;
    (void) caps;
    return false;
#endif
}

bool q4g_fitq_amd_mm_pair_fast(q4g_stream_t s, const q4a_mm & a0, const q4a_mm & a1, const q4_gpu_caps * caps) {
#if defined(Q4_GPU_HIP) && !defined(Q4_GPU_EMU)
    if (caps == nullptr || caps->sched_units() < 32 || a0.T <= 0 || a0.T > 8 || a1.T != a0.T ||
        a0.cols != nullptr || a1.cols != nullptr || a0.tiles != nullptr || a1.tiles != nullptr ||
        a0.w.type != q4::T_FITQ || a1.w.type != q4::T_FITQ || a0.w.fitq == nullptr || a1.w.fitq == nullptr ||
        a0.w.n_in != 2048 || a1.w.n_in != 2048 || a0.w.fitq_rot_in != 2048 || a1.w.fitq_rot_in != 2048 ||
        a0.w.fitq_rot_out != 128 || a1.w.fitq_rot_out != 128 ||
        (a0.w.n_out & 127) != 0 || (a1.w.n_out & 127) != 0 || a0.w.n_out <= 0 || a1.w.n_out <= 0) {
        return false;
    }
    const int32_t tc  = a0.T <= 1 ? 1 : (a0.T <= 2 ? 2 : (a0.T <= 4 ? 4 : 8));
    const size_t  lds = q4k_fitq_amd_dec512_fused_lds(tc, 2048);
    if (q4g_fitq_amd_smem_lim(caps) < lds) {
        return false;
    }
    const int32_t    s0 = a0.w.n_out / 128;
    const int32_t    s1 = a1.w.n_out / 128;
    q4a_fitq_amd_dec h0{};
    h0.mm      = a0;
    h0.x_in    = a0.x;
    h0.ldx_in  = a0.ldx;
    h0.t_off   = 0;
    h0.t_count = a0.T;
    h0.ks      = 1;
    h0.tc_cap  = tc;
    h0.mode    = 0;
    q4a_fitq_amd_dec h1{};
    h1.mm      = a1;
    h1.x_in    = a1.x;
    h1.ldx_in  = a1.ldx;
    h1.t_off   = 0;
    h1.t_count = a1.T;
    h1.ks      = 1;
    h1.tc_cap  = tc;
    h1.mode    = 0;
    void (*k)(const q4a_fitq_amd_dec, const q4a_fitq_amd_dec, int32_t) = nullptr;
    switch (tc) {
        case 1: k = &q4g_fitq_amd_dec512_pair_entry<1, 2048>; break;
        case 2: k = &q4g_fitq_amd_dec512_pair_entry<2, 2048>; break;
        case 4: k = &q4g_fitq_amd_dec512_pair_entry<4, 2048>; break;
        default: k = &q4g_fitq_amd_dec512_pair_entry<8, 2048>; break;
    }
    Q4_LAUNCH(k, dim3((unsigned) (s0 + s1), 1u, 1u), dim3((unsigned) q4k_fitq_amd_dec512_nt), lds, s, h0, h1, s0);
    q4g_fitq_check_err("fitq_amd_dec512_pair");
    return true;
#else
    (void) s;
    (void) a0;
    (void) a1;
    (void) caps;
    return false;
#endif
}

bool q4g_fitq_cu_dec_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return q4g_fitq_cu_dec_capable_cur();
#else
    return false;
#endif
}

bool q4g_fitq_tc_f16_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return q4g_fitq_tc_f16_capable_cur();
#else
    return false;
#endif
}

bool q4g_fitq_tc_f16_str72_supported() {
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    return q4g_fitq_tc_f16_str72_capable_cur();
#else
    return false;
#endif
}

void q4g_fitq_prepare_imma(q4_gpu_caps * caps) {
#if Q4K_FITQ_IMMA_HOST_ENABLED
    q4g_fitq_prepare_imma_mode(caps, q4g_fitq_imma_env_mode(), false);
#else
    (void) caps;
#endif
}

uint64_t q4g_fitq_imma_launch_count() {
#if Q4K_FITQ_IMMA_HOST_ENABLED
    return q4g_fitq_imma_launch_counter().load(std::memory_order_relaxed);
#else
    return 0ull;
#endif
}

void q4g_fitq_check() {
    q4g_check_kernel(&q4g_fitq_rot_in_entry, q4k_fitq_nt, "q4g_fitq_rot_in");
    q4g_check_kernel(&q4g_fitq_fwht_stage_entry, q4k_fitq_nt, "q4g_fitq_fwht_stage");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<1>, q4k_fitq_nt, "q4g_fitq_mm_canon<1>");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<2>, q4k_fitq_nt, "q4g_fitq_mm_canon<2>");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<4>, q4k_fitq_nt, "q4g_fitq_mm_canon<4>");
    q4g_check_kernel(&q4g_fitq_mm_canon_entry<8>, q4k_fitq_nt, "q4g_fitq_mm_canon<8>");
    q4g_check_kernel(&q4g_fitq_moe_mat_entry, q4k_fitq_nt, "q4g_fitq_moe_mat");
    q4g_check_kernel(&q4g_fitq_moe_swiglu_entry, q4k_fitq_nt, "q4g_fitq_moe_swiglu");
    q4g_check_kernel(&q4g_fitq_moe_down_comb_entry, q4k_fitq_nt, "q4g_fitq_moe_down_comb");
    q4g_check_kernel(&q4g_fitq_rot_a8_entry, q4k_fitq_nt, "q4g_fitq_rot_a8");
    q4g_check_kernel(&q4g_fitq_rot_a8_w512_entry, q4k_fitq_nt, "q4g_fitq_rot_a8_w512");
    q4g_check_kernel(&q4g_fitq_rot_a8_w512_swiglu_bf16_entry, q4k_fitq_nt, "q4g_fitq_rot_a8_w512_swiglu_bf16");
    q4g_check_kernel(&q4g_fitq_rot_a8_w512_1w_entry, 32, "q4g_fitq_rot_a8_w512_1w");
    q4g_check_kernel(&q4g_fitq_rot_a8_fast_k_entry<512, 128>, 128, "q4g_fitq_rot_a8_fast_k<512,128>");
    q4g_check_kernel(&q4g_fitq_rot_a8_fast_k_entry<2048, 512>, 512, "q4g_fitq_rot_a8_fast_k<2048,512>");
    q4g_check_kernel(&q4g_fitq_rot_a8_fast_k_entry<4096, 512>, 512, "q4g_fitq_rot_a8_fast_k<4096,512>");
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
    q4g_check_kernel(&q4g_fitq_moe_grp_entry, q4k_fitq_moe_grp_nt, "q4g_fitq_moe_grp");
#if defined(Q4_GPU_CUDA) && !defined(Q4_GPU_EMU)
    if (q4g_fitq_cu_dec_supported()) {
        q4g_check_kernel(&q4g_fitq_cu_slab128_t1_entry<0>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_slab128_1");
        q4g_check_kernel(&q4g_fitq_cu_slab128_t1_entry<512>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_slab128_1_r512");
        q4g_check_kernel(&q4g_fitq_cu_slab128_entry<2>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_slab128_2");
        q4g_check_kernel(&q4g_fitq_cu_slab128_entry<4>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_slab128_4");
        q4g_check_kernel(&q4g_fitq_cu_slab128_entry<8>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_slab128_8");
        q4g_check_kernel(&q4g_fitq_cu_moe_grp_entry<2>, q4k_fitq_cu_slab_nt, "q4g_fitq_cu_moe_grp_2");
    }
    if (q4g_fitq_tc_f16_supported()) {
        q4g_check_kernel(&q4g_fitq_tc_f16_entry<64, false, 64>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_64_f0_bn64");
        q4g_check_kernel(&q4g_fitq_tc_f16_entry<64, true, 64>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_64_f1_bn64");
        q4g_check_kernel(&q4g_fitq_tc_f16_entry<64, false, 32>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_64_f0_bn32");
        q4g_check_kernel(&q4g_fitq_tc_f16_entry<64, true, 32>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_64_f1_bn32");
    }
    if (q4g_fitq_tc_f16_str72_supported()) {
        q4g_check_kernel(&q4g_fitq_tc_f16_entry<72, false, 64>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_72_f0_bn64");
        q4g_check_kernel(&q4g_fitq_tc_f16_entry<72, true, 64>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_72_f1_bn64");
        q4g_check_kernel(&q4g_fitq_tc_f16_entry<72, false, 32>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_72_f0_bn32");
        q4g_check_kernel(&q4g_fitq_tc_f16_entry<72, true, 32>, q4k_fitq_tc_nt, "q4g_fitq_tc_f16_72_f1_bn32");
    }
    if (q4g_fitq_tc_v70_capable_cur()) {
        q4g_check_kernel(&q4g_fitq_v70_deq_w_entry, q4k_fitq_tc_v70_bn128_nt, "q4g_fitq_v70_deq_w");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<false, -2>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f0");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<true, -2>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f1");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<false, -1>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f0_cm1");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<true, -1>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f1_cm1");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<false, 2>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f0_c2");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<true, 2>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f1_c2");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<false, 3>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f0_c3");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<true, 3>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f1_c3");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<false, 4>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f0_c4");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<true, 4>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f1_c4");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<false, 5>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f0_c5");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<true, 5>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f1_c5");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<false, 6>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f0_c6");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn64_entry<true, 6>, q4k_fitq_tc_v70_bn64_nt, "q4g_fitq_tc_v70_bn64_f1_c6");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn128_entry<false, false>, q4k_fitq_tc_v70_bn128_nt, "q4g_fitq_tc_v70_bn128_f0");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn128_entry<true, false>, q4k_fitq_tc_v70_bn128_nt, "q4g_fitq_tc_v70_bn128_f1");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn128_entry<false, true>, q4k_fitq_tc_v70_bn128_nt, "q4g_fitq_tc_v70_bn128_p0");
        q4g_check_kernel(&q4g_fitq_tc_v70_bn128_entry<true, true>, q4k_fitq_tc_v70_bn128_nt, "q4g_fitq_tc_v70_bn128_p1");
    }
#endif
#if Q4K_FITQ_IMMA_HOST_ENABLED
    if (q4g_fitq_imma_hw_capable()) {
        q4g_check_kernel(&q4g_fitq_imma_group_entry, q4k_fitq_imma_group_nt, "q4g_fitq_imma_group");
        q4g_check_kernel(&q4g_fitq_imma_mv_entry<1>, q4k_fitq_imma_mv_nt, "q4g_fitq_imma_mv<1>");
        q4g_check_kernel(&q4g_fitq_imma_mv_entry<2>, q4k_fitq_imma_mv_nt, "q4g_fitq_imma_mv<2>");
        q4g_check_kernel(&q4g_fitq_imma_gemm_entry<128, 64, false>, q4k_fitq_imma_gemm64_nt,
                         "q4g_fitq_imma_gemm<128,64>");
        q4g_check_kernel(&q4g_fitq_imma_gemm_entry<128, 64, true>, q4k_fitq_imma_gemm64_nt,
                         "q4g_fitq_imma_gemm<128,64,sx>");
        q4g_check_kernel(&q4g_fitq_imma_gemm_entry<256, 128, false>, q4k_fitq_imma_gemm128_nt,
                         "q4g_fitq_imma_gemm<256,128>");
    }
    // Note: Do NOT run the IMMA self-check here; q4g_fitq_check() runs for every model including GGUF.
    // The self-check runs only from q4g_fitq_prepare_imma() inside reserve_fitq() when a FITQ model is loaded.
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
    q4g_check_kernel(&q4g_fitq_amd_plain8_bp4_full_entry<1>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_plain8_bp4_full<1>");
    q4g_check_kernel(&q4g_fitq_amd_plain8_bp4_full_entry<2>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_plain8_bp4_full<2>");
    q4g_check_kernel(&q4g_fitq_amd_plain8_bp4_full_entry<4>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_plain8_bp4_full<4>");
    q4g_check_kernel(&q4g_fitq_amd_plain8_bp4_full_entry<8>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_plain8_bp4_full<8>");
    q4g_check_kernel(&q4g_fitq_amd_bp4_prep_entry, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_bp4_prep");
    q4g_check_kernel(&q4g_fitq_amd_bp4_stage1_entry<1>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_bp4_stage1<1>");
    q4g_check_kernel(&q4g_fitq_amd_bp4_stage1_entry<2>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_bp4_stage1<2>");
    q4g_check_kernel(&q4g_fitq_amd_bp4_stage1_entry<4>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_bp4_stage1<4>");
    q4g_check_kernel(&q4g_fitq_amd_bp4_stage1_entry<8>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_bp4_stage1<8>");
    q4g_check_kernel(&q4g_fitq_amd_bp4_seed_entry, 64, "q4g_fitq_amd_bp4_seed");
    q4g_check_kernel(&q4g_fitq_amd_bp4_stage2_entry, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_bp4_stage2");
    q4g_check_kernel(&q4g_fitq_amd_bp4_fin_entry, 32, "q4g_fitq_amd_bp4_fin");
    q4g_check_kernel(&q4g_fitq_amd_bp4_top_seed1_entry, q4g_bp4_top_nt, "q4g_fitq_amd_bp4_top_seed1");
    q4g_check_kernel(&q4g_fitq_amd_bp4_top_seed2_entry, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_bp4_top_seed2");
    q4g_check_kernel(&q4g_fitq_amd_bp4_top_stage2_entry, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_bp4_top_stage2");
    q4g_check_kernel(&q4g_fitq_amd_bp4_top_fix_entry, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_bp4_top_fix");
    q4g_check_kernel(&q4g_fitq_amd_bp4_top_pick_entry, q4g_bp4_top_nt, "q4g_fitq_amd_bp4_top_pick");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<1>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<1>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<1, 512, false>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<1,512>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<1, 512, true>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<1,512,sw>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<1, 2048>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<1,2048>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<2>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<2>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<4>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<4>");
    q4g_check_kernel(&q4g_fitq_amd_slab128_entry<8>, q4k_fitq_amd_dec_nt, "q4g_fitq_amd_slab128<8>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_entry<1>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512<1>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_entry<1, 2048>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512<1,2048>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_entry<2>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512<2>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_entry<4>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512<4>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_entry<8>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512<8>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_pair_entry<1, 2048>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512_pair<1,2048>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_pair_entry<2, 2048>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512_pair<2,2048>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_pair_entry<4, 2048>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512_pair<4,2048>");
    q4g_check_kernel(&q4g_fitq_amd_dec512_pair_entry<8, 2048>, q4k_fitq_amd_dec512_nt, "q4g_fitq_amd_dec512_pair<8,2048>");
    q4g_check_kernel(&q4g_fitq_amd_rot512_entry, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot512");
    q4g_check_kernel(&q4g_fitq_amd_rot512_swiglu_bf16_entry, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot512_swiglu_bf16");
    q4g_check_kernel(&q4g_fitq_amd_rot512_swiglu_f32_entry, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot512_swiglu_f32");
    q4g_check_kernel(&q4g_fitq_amd_rot_wide_entry<1024>, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot_wide<1024>");
    q4g_check_kernel(&q4g_fitq_amd_rot_wide_entry<2048>, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot_wide<2048>");
    q4g_check_kernel(&q4g_fitq_amd_rot_wide_entry<4096>, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot_wide<4096>");
    q4g_check_kernel(&q4g_fitq_amd_rot_wide_entry<8192>, q4k_fitq_amd_rot_nt, "q4g_fitq_amd_rot_wide<8192>");
#endif
}
