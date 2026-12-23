#pragma once
// Native Intel SYCL (sub-group 16) kernels for maya-nemochonk:
//   1. Xe2 XMX (joint_matrix<half, 8, 16, 16>) wave-grouped fused MXFP4 MoE up/down prefill kernels.
//   2. Xe2 XMX (joint_matrix<bfloat16, 8, 16, 16>) dense BF16 & Q8_0 prefill GEMM kernels (zero oneMKL, zero VRAM dequant).
//   3. Portable SG=16 coalesced uint4 BF16 decode/MTP (T=1..8) single & fused-6 GEMV/GEMM kernels.
//   4. Portable SG=16 FP32 FMA MXFP4 MoE decode & small-batch (T=1..8 MTP) kernels (replaces software __dp4a).
// Zero FP64, zero CUDA/HIP dependencies; compiled only when MAYA_ENABLE_SYCL is enabled.

#include <cstdint>

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace nc_sycl {

struct XmxTile {
    int32_t u;       // wave expert index (0 .. w_u - 1)
    int32_t p0;      // pair offset in wave_pairs for this expert
    int32_t n0;      // local pair offset within this expert (multiple of 32)
    int32_t m_tile;  // valid pairs in this tile (1 .. 32)
};

struct Bf16MultiDesc {
    int n_mats = 0;
    const uint16_t * W[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    float * y[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int n_out[6] = {0, 0, 0, 0, 0, 0};
    int y_stride[6] = {0, 0, 0, 0, 0, 0};
    int cum_out[7] = {0, 0, 0, 0, 0, 0, 0};
};

struct Q8MultiDesc {
    int n_mats = 0;
    const int32_t * Wq[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    const uint16_t * Wd[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    float * y[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int n_out[6] = {0, 0, 0, 0, 0, 0};
    int y_stride[6] = {0, 0, 0, 0, 0, 0};
    int cum_out[7] = {0, 0, 0, 0, 0, 0, 0};
};

// Returns true when q's device supports Xe2 SG=16 FP16/BF16 XMX joint_matrix (bmg_g21 / lnl_m / pvc)
// AND NC_SYCL_XMX was enabled at compile time.
bool xmx_moe_supported(sycl::queue & q);

// Native Xe2 XMX BF16 dense prefill GEMM (T > 8):
//   y[t * y_stride + r] = [clamped_relu2]( sum_k W_bf16[r, k] * x[t * x_stride + k] )
// Requirements: (n_in % 32) == 0, T > 0, n_out > 0. Zero oneMKL, zero extra VRAM.
void launch_xmx_gemm_bf16(sycl::queue & q,
                          const uint16_t * W, const float * x, int x_stride,
                          float * y, int y_stride, int n_out, int n_in, int T, bool relu2);

// Native Xe2 XMX Q8_0 dense prefill GEMM (T > 8, raw 34B or packed 16B q8_q/q8_d):
//   y[t * y_stride + r] = [clamped_relu2]( sum_k deq(W_q8[r, k]) * x[t * x_stride + k] )
// Requirements: (n_in % 32) == 0, T > 0, n_out > 0. Zero oneMKL, zero extra VRAM.
void launch_xmx_gemm_q8_0(sycl::queue & q,
                          const uint8_t * W_raw, const int32_t * Wq_packed, const uint16_t * Wd_packed,
                          const float * x, int x_stride,
                          float * y, int y_stride, int n_out, int n_in, int T, bool relu2);

// Native SG=16 coalesced uint4 BF16 decode/MTP GEMV/GEMM (T = 1..8).
// Requirements: (n_in % 8) == 0, 1 <= T <= 8.
void launch_fp32_gemv_bf16(sycl::queue & q,
                           const uint16_t * W, const float * x, int x_stride,
                           float * y, int y_stride, int n_out, int n_in, int T, bool relu2);

// Native SG=16 coalesced uint4 fused multi-projection BF16 decode/MTP GEMV/GEMM (T = 1..8, up to 6 mats).
// Requirements: (n_in % 8) == 0, 1 <= T <= 8, all n_out[m] even when T == 1.
void launch_fp32_gemv_bf16_multi(sycl::queue & q,
                                 const Bf16MultiDesc & desc, const float * x, int x_stride,
                                 int n_in, int T);

// Native SG=16 coalesced int4 packed Q8_0 decode/MTP GEMV/GEMM (T = 1..8).
// Requirements: (n_in % 32) == 0, 1 <= T <= 8.
void launch_fp32_gemv_q8_0(sycl::queue & q,
                           const int32_t * Wq, const uint16_t * Wd,
                           const float * x, int x_stride,
                           float * y, int y_stride, int n_out, int n_in, int T, bool relu2);

// Native SG=16 coalesced int4 fused multi-projection Q8_0 decode/MTP GEMV/GEMM (T = 1..8, up to 6 mats).
// Requirements: (n_in % 32) == 0, 1 <= T <= 8, all n_out[m] even when T == 1.
void launch_fp32_gemv_q8_0_multi(sycl::queue & q,
                                 const Q8MultiDesc & desc, const float * x, int x_stride,
                                 int n_in, int T);

// Wave-grouped fused MXFP4 -> FP16 XMX MoE UP:
//   exp_up16[(p0 + n0 + j) * n_out + r] = clamped_relu2( (W_up[u][r,:] . x16[tok,:]) * x16_scale[tok] )
// where tok = wave_pairs[p0 + n0 + j] / k.
// Requirements: (n_in % 32) == 0, n_tiles > 0.
void launch_xmx_moe_up_grouped(sycl::queue & q,
                               const uint8_t * const * up_ptrs_d,
                               const XmxTile * tiles_d,
                               const int32_t * wave_pairs_d,
                               const void * x16_d,
                               const float * x16_scale_d,
                               void * exp_up16_d,
                               int n_in, int n_out, int k, int n_tiles);

// Wave-grouped fused MXFP4 -> FP16 XMX MoE DOWN:
//   buf_a[pair * n_out + r] = (W_dn[u][r,:] . exp_up16[p_loc,:]) * router_wts[pair]
// where p_loc = p0 + n0 + j, pair = wave_pairs[p_loc].
// Requirements: (n_in % 32) == 0, n_tiles > 0.
void launch_xmx_moe_down_grouped(sycl::queue & q,
                                 const uint8_t * const * dn_ptrs_d,
                                 const XmxTile * tiles_d,
                                 const int32_t * wave_pairs_d,
                                 const float * router_wts_d,
                                 const void * exp_up16_d,
                                 float * buf_a_d,
                                 int n_in, int n_out, int n_tiles);

// Native SG=16 FP32 FMA MXFP4 MoE UP for T=1 decode (replaces quant_x_q8 + software dp4a).
// Computes clamped_relu2(W_up[eid] . x) for each slot 0..k-1.
void launch_fp32_moe_up_t1(sycl::queue & q,
                           const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                           int n_in, int n_out, const int32_t * ids_d, int k,
                           const float * x_d, float * y_d);

// Native SG=16 FP32 FMA MXFP4 MoE DOWN for T=1 decode (replaces quant_x_q8 + software dp4a).
void launch_fp32_moe_down_t1(sycl::queue & q,
                             const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                             int n_in, int n_out, const int32_t * ids_d, const float * wts_d, int k,
                             const float * xup_d, float * slot_out_d);

// Native SG=16 FP32 FMA MXFP4 grouped MoE UP for small-batch decode / MTP verify (T >= 2).
void launch_fp32_moe_up_grouped(sycl::queue & q,
                                const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                int n_in, int n_out, int k,
                                const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                const float * x_d, float * y_d, bool compact_up);

// Native SG=16 FP32 FMA MXFP4 grouped MoE DOWN for small-batch decode / MTP verify (T >= 2).
void launch_fp32_moe_down_grouped(sycl::queue & q,
                                  const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                  int n_in, int n_out,
                                  const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                  const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                  const float * wts_d, const float * xup_d, float * slot_out_d,
                                  bool compact_up);

// True for IQ types supported natively by SYCL Xe2 XMX & SG=16 FP32 MoE kernels
// (IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS).
bool xmx_iq_type_ok(uint32_t type);

// Wave-grouped fused IQ -> FP16 XMX MoE UP / DOWN (requirements: (n_in % 256) == 0, n_tiles > 0).
void launch_xmx_iq_moe_up_grouped(sycl::queue & q, uint32_t type,
                                  const uint8_t * const * up_ptrs_d,
                                  const XmxTile * tiles_d,
                                  const int32_t * wave_pairs_d,
                                  const void * x16_d,
                                  const float * x16_scale_d,
                                  void * exp_up16_d,
                                  int n_in, int n_out, int k, int n_tiles);

void launch_xmx_iq_moe_down_grouped(sycl::queue & q, uint32_t type,
                                    const uint8_t * const * dn_ptrs_d,
                                    const XmxTile * tiles_d,
                                    const int32_t * wave_pairs_d,
                                    const float * router_wts_d,
                                    const void * exp_up16_d,
                                    float * buf_a_d,
                                    int n_in, int n_out, int n_tiles);

// Native SG=16 FP32 FMA IQ MoE UP / DOWN for T=1 decode (replaces quant_x_q8 + software dp4a).
void launch_fp32_iq_moe_up_t1(sycl::queue & q, uint32_t type,
                              const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                              int n_in, int n_out, const int32_t * ids_d, int k,
                              const float * x_d, float * y_d);

void launch_fp32_iq_moe_down_t1(sycl::queue & q, uint32_t type,
                                const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                int n_in, int n_out, const int32_t * ids_d, const float * wts_d, int k,
                                const float * xup_d, float * slot_out_d);

// Native SG=16 FP32 FMA grouped IQ MoE UP / DOWN for small-batch decode / MTP verify (T >= 2).
void launch_fp32_iq_moe_up_grouped(sycl::queue & q, uint32_t type,
                                   const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                   int n_in, int n_out, int k,
                                   const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                   const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                   const float * x_d, float * y_d, bool compact_up);

void launch_fp32_iq_moe_down_grouped(sycl::queue & q, uint32_t type,
                                     const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                     int n_in, int n_out,
                                     const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                     const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                     const float * wts_d, const float * xup_d, float * slot_out_d,
                                     bool compact_up);

}  // namespace nc_sycl
