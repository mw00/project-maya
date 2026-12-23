// Project Maya - nemochonk
//
// Single-source CUDA / HIP / SYCL IQ and K-quant GPU kernels for NemoChonk:
//   - Routed MoE experts (up + clamped_relu2, down * weight): IQ2_XXS, IQ2_XS, IQ2_S,
//     IQ3_XXS, IQ3_S, IQ4_XS, Q2_K, Q3_K, Q4_K, Q6_K (decode dp4a, grouped prefill dp4a,
//     HIP RDNA3/3.5/4 BF16 WMMA grouped prefill, and FP16 dequant for SYCL oneMKL/XMX).
//   - Dense / embedding support for Q6_K (and generic IQ fallback) alongside existing BF16 / Q8_0 / F32.
#pragma once

#include <cstddef>
#include <cstdint>

namespace nc {

// True when `type` is supported for routed MoE experts (MXFP4 + IQ2/IQ3/IQ4_XS + Q2_K/Q3_K/Q4_K/Q6_K).
bool iq_gpu_expert_supported(uint32_t type);

// True when `type` is an IQ / K-quant type handled by nc_iq_gpu.cu (everything in iq_gpu_expert_supported except MXFP4).
bool iq_gpu_is_iq_or_k(uint32_t type);

// True when `type` is supported by the HIP RDNA3/3.5/4 BF16 WMMA grouped MoE kernels.
bool iq_gpu_wmma_supported(uint32_t type);

// Decode / verify-window MoE up projection (with fused clamped_relu2):
//   y[(t * k + slot) * n_out + row] = clamped_relu2(W_up[ids[t*k+slot], row] . x[t])
// xq: int8_t [T, n_in] quantized per 32 elements with float scales xd [T, n_in / 32].
void iq_gpu_launch_moe_up_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                               uint64_t expert_stride, int n_in, int n_out,
                               const int32_t * ids, int k, int T,
                               const void * xq, const float * xd, float * y, void * stream);

// Decode / verify-window MoE down projection (scaled by router weight):
//   slot_out[(t * k + slot) * n_out + row] = wts[t*k+slot] * (W_dn[ids[t*k+slot], row] . xup[t*k+slot])
void iq_gpu_launch_moe_down_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                 uint64_t expert_stride, int n_in, int n_out,
                                 const int32_t * ids, const float * wts, int k, int T,
                                 const void * xq, const float * xd, float * slot_out, void * stream);

// Grouped multi-token MoE up projection (dp4a, handles T >= 2 up to C = 2048/4096):
// Reads each active expert's weights once per 16-token chunk. Supports wave_local for SYCL staged waves.
// T (default 0 = unknown) enables the MAYA_NC_IQ_SMALL_T dispatch (R4, default on, 0: off): at T <= 32 with
// avg pairs/expert <= 2, the lean CM<=2 small kernel is used instead of the register-fat CM=16 kernel.
void iq_gpu_launch_moe_up_grouped_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                       uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                       const int32_t * uniq_eids, const int32_t * exp_off,
                                       const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                       const void * xq, const float * xd, float * y,
                                       bool wave_local, void * stream, int T = 0);

// Grouped multi-token MoE down projection (dp4a, handles T >= 2 up to C = 2048/4096).
void iq_gpu_launch_moe_down_grouped_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                         uint64_t expert_stride, int n_in, int n_out, int max_u,
                                         const int32_t * uniq_eids, const int32_t * exp_off,
                                         const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                         const float * wts, const void * xq, const float * xd,
                                         float * slot_out, bool wave_local, void * stream, int T = 0);

// MARLIN-GEMV-DP4A (CUDA sm_70+, Q3_K/Q4_K only): persistent-CTA, SMEM double-buffered grouped MoE over an
// offline-repacked weight layout ([expert][sb][rowtile][128 rows][SBPAD], SBPAD=112/144, 16 B aligned).
// The repack is cached per tensor identity (device + W/table + shapes) and only experts actually routed are
// repacked into compact slots; table-mode entries are revalidated against the live table pointers each call.
// Returns false (zero side effects on outputs) when unsupported or repack allocation fails, so callers fall
// back cleanly to iq_gpu_launch_moe_up/down_grouped_dp4a. Requires n_out % 128 == 0, n_in % 256 == 0, n_in <= 4096.
// Backend wiring gates this behind MAYA_NC_MOE_MARLIN (default off); these launchers always attempt when called.
bool iq_gpu_marlin_enabled();
bool iq_gpu_launch_moe_up_grouped_marlin_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                              uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                              const int32_t * uniq_eids, const int32_t * exp_off,
                                              const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                              const void * xq, const float * xd, float * y,
                                              bool wave_local, void * stream);
bool iq_gpu_launch_moe_down_grouped_marlin_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                uint64_t expert_stride, int n_in, int n_out, int max_u,
                                                const int32_t * uniq_eids, const int32_t * exp_off,
                                                const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                const float * wts, const void * xq, const float * xd,
                                                float * slot_out, bool wave_local, void * stream);

// Load-time MARLIN repack (MAYA_NC_MOE_MARLIN_LOAD=1, default off; CUDA sm_70+ only, Q3_K/Q4_K):
// the backend transposes every VRAM-resident expert ONCE at load into the MARLIN layout
// [b][rowtile][128 rows][SBPAD] (SBPAD=112/144) at pitch rep_stride, replacing the legacy buffers
// (Q4_K: rep_stride == expert_stride, 0% extra VRAM; Q3_K: +1.82%). The two launchers below then
// run the lean DIRECT/table-backed fast kernel (LEGACY_FB=false) straight over those buffers:
// no prepare kernel, no per-call repack kernel, no ring pool. table == nullptr -> contiguous
// eid-indexed repacked tensor at W (pitch rep_stride); table != nullptr -> device table whose
// entries point at repacked slots (null entry = expert not resident here, output left untouched,
// matching the legacy grouped kernels). wave_local must be false. Returns false only on
// unsupported shapes/types or launch failure — callers must NOT fall back to a legacy-layout
// kernel over repacked buffers (that would read transposed weights).
bool iq_gpu_marlin_load_enabled();
bool iq_gpu_marlin_load_supported(uint32_t type, int n_in, int n_out);
uint64_t iq_gpu_marlin_rep_stride(uint32_t type, int n_in, int n_out);
// Transpose n_slots legacy experts (pitch src_stride) from src into MARLIN layout at dst
// (pitch iq_gpu_marlin_rep_stride(type, n_in, n_out), slot-indexed). Async on stream.
bool iq_gpu_marlin_repack_pool(uint32_t type, const uint8_t * src, uint8_t * dst, uint32_t n_slots,
                               uint64_t src_stride, int n_in, int n_out, void * stream);
bool iq_gpu_launch_moe_up_grouped_marlin_load_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                  uint64_t rep_stride, int n_in, int n_out, int k, int max_u,
                                                  const int32_t * uniq_eids, const int32_t * exp_off,
                                                  const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                  const void * xq, const float * xd, float * y,
                                                  bool wave_local, void * stream, int cap_exp = 0);
bool iq_gpu_launch_moe_down_grouped_marlin_load_dp4a(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                    uint64_t rep_stride, int n_in, int n_out, int max_u,
                                                    const int32_t * uniq_eids, const int32_t * exp_off,
                                                    const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                    const float * wts, const void * xq, const float * xd,
                                                    float * slot_out, bool wave_local, void * stream, int cap_exp = 0);

// HIP RDNA3/3.5/4 native BF16 WMMA grouped MoE up / down projections (no-op / throws outside HIP WMMA builds).
void iq_gpu_launch_moe_up_grouped_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                       uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                       const int32_t * uniq_eids, const int32_t * exp_off,
                                       const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                       const float * latent_d, const short * latent_bf16,
                                       short * y_bf16, void * stream);

void iq_gpu_launch_moe_down_grouped_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                         uint64_t expert_stride, int n_in, int n_out, int max_u,
                                         const int32_t * uniq_eids, const int32_t * exp_off,
                                         const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                         const float * wts, const short * x_bf16,
                                         float * slot_out, void * stream);

// CUDA sm_70+ FP16 WMMA Tensor Core grouped MoE up / down projections (x16 / y_h are __half device pointers).
void iq_gpu_launch_moe_up_grouped_cuda_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                            uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                            const int32_t * uniq_eids, const int32_t * exp_off,
                                            const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                            const void * x16, const float * x16_scale,
                                            void * y_h, void * stream);

void iq_gpu_launch_moe_down_grouped_cuda_wmma(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                              uint64_t expert_stride, int n_in, int n_out, int max_u,
                                              const int32_t * uniq_eids, const int32_t * exp_off,
                                              const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                              const float * wts, const void * x_h,
                                              float * slot_out, void * stream);

// CUDA FP16 WMMA grouped MoE over LOAD-TIME-repacked MARLIN experts (Q3_K/Q4_K only, prefill):
// same kernels with MARLIN_LAYOUT addressing [b][rowtile][128 rows][SBPAD] at pitch rep_stride
// (validated against iq_gpu_marlin_rep_stride; requires n_out % 128 == 0). table == nullptr ->
// contiguous eid-indexed repacked tensor at W; table entries point at repacked slots (null entry =
// expert not resident, output untouched). Zero extra VRAM (reads the repacked buffers in place).
// Returns false on unsupported type/shape/pitch — callers must NOT fall back to a legacy-layout
// kernel over repacked buffers (that would read transposed weights).
bool iq_gpu_launch_moe_up_grouped_cuda_wmma_marlin_load(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                       uint64_t rep_stride, int n_in, int n_out, int k, int max_u,
                                                       const int32_t * uniq_eids, const int32_t * exp_off,
                                                       const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                       const void * x16, const float * x16_scale,
                                                       void * y_h, void * stream, int cap_exp = 0);
bool iq_gpu_launch_moe_down_grouped_cuda_wmma_marlin_load(uint32_t type, const uint8_t * W, const uint8_t * const * table,
                                                         uint64_t rep_stride, int n_in, int n_out, int max_u,
                                                         const int32_t * uniq_eids, const int32_t * exp_off,
                                                         const int32_t * sorted_pairs, const int32_t * d_n_uniq,
                                                         const float * wts, const void * x_h,
                                                         float * slot_out, void * stream, int cap_exp = 0);

// Dequantize [n_out, n_in] IQ/K-quant matrix rows [row0 .. row0 + n_rows) into FP16 dst [n_rows, n_in],
// multiplied by `w_scale` (for SYCL oneMKL / XMX GEMM and dense Q6_K prefill).
// dst is a device pointer to `__half` (uint16_t storage).
void iq_gpu_dequant_to_f16(uint32_t type, const uint8_t * W, void * dst_f16,
                           int row0, int n_rows, int n_in, float w_scale, void * stream);

// MARLIN-DENSE-DP4A (CUDA sm_70+, Q3_K/Q4_K only, env MAYA_NC_DENSE_MARLIN default OFF): dense
// matrices are repacked ONCE at load into the same MARLIN layout as the grouped MoE path
// ([b][rowtile][128 rows][SBPAD], SBPAD=112/144) and read by a single-weight-pass SMEM
// double-buffered dp4a GEMM (T=1..16), instead of the warp-per-row legacy tile kernel whose
// scalar byte-gather decode runs at ~31 GB/s on this model (see marlin-dense-dp4a-report.md).
// Supported shapes: n_out % 128 == 0 and n_in % 256 == 0 (NO 4096 cap on n_in; e.g. attn_k
// [3072,9216] and ffn_up [3072,12288] qualify, while ssm_alpha [3072,24] / ssm_beta [3072,72]
// are correctly skipped). The launchers below take REPACked buffers only; callers must never
// run a legacy-layout kernel over them (or vice versa).
bool iq_gpu_dense_marlin_enabled();
bool iq_gpu_dense_marlin_supported(uint32_t type, int n_in, int n_out);
uint64_t iq_gpu_dense_marlin_rep_stride(uint32_t type, int n_in, int n_out);
// Transpose ONE dense [n_out, n_in] matrix (legacy row-major at src, pitch src_stride) into
// MARLIN layout at dst (pitch iq_gpu_dense_marlin_rep_stride). Async on stream.
bool iq_gpu_dense_marlin_repack(uint32_t type, const uint8_t * src, uint8_t * dst, uint64_t src_stride,
                                int n_in, int n_out, void * stream);
// Dense MARLIN dp4a GEMM over a repacked matrix: y[t*y_stride + row] = Wrep[row,:] . xq[t]
// (optional fused clamped_relu2), T=1..16. Returns false (zero side effects) on unsupported
// type/shape/T.
bool iq_gpu_launch_dense_marlin_dp4a(uint32_t type, const uint8_t * Wrep, const void * xq, const float * xd,
                                     float * y, int y_stride, int n_out, int n_in, int T,
                                     bool relu2, void * stream);
// MARLIN-DENSE-WMMA (CUDA sm_70+, Q3_K/Q4_K, 5 <= T <= 16): fused FP16 WMMA dense GEMM over the
// same repacked buffers and Q8_0 activation inputs as the dp4a launcher above. Weights and
// activations are dequantized to FP16 in SMEM and fed to wmma::mma_sync<16,16,16,__half>
// directly — no global FP16 writeback, no cuBLAS. At m=16 the WMMA tile has zero padding waste
// (at T<16 rows >= T are zero-filled and never stored); FP16 Tensor Cores (~125 TFLOPS on
// V100) dwarf __dp4a (~28 TOPS), which compute-bounds the dp4a kernel at T=16.
// Env MAYA_NC_DENSE_MARLIN_WMMA: explicit value wins ("0"/"off"/... =
// dp4a dispatch in the backend); unset inherits MAYA_NC_DENSE_MARLIN (default on when dense
// MARLIN is on). Returns false (zero side effects) on unsupported type/shape/T/device.
bool iq_gpu_dense_marlin_wmma_enabled();
bool iq_gpu_launch_dense_marlin_wmma(uint32_t type, const uint8_t * Wrep, const void * xq, const float * xd,
                                     float * y, int y_stride, int n_out, int n_in, int T,
                                     bool relu2, void * stream);
// Fused multi-matrix MARLIN-DENSE-WMMA (2..4 same-type matrices sharing xq/xd, e.g. GDP wq+wk+wv+wgate).
// Combines rtiles across all matrices into one full-occupancy WMMA launch + one scatter-reduce.
bool iq_gpu_launch_dense_marlin_wmma_multi(uint32_t type, int n_mats, const uint8_t * const * Wreps,
                                           float * const * ys, const int * n_outs, const int * y_strides,
                                           const void * xq, const float * xd, int n_in, int T, void * stream);
// MARLIN-layout dequantize to FP16 for the TC prefill path over repacked dense matrices:
// same rows/w_scale semantics as iq_gpu_dequant_to_f16 (any row0 chunk), but blk pointers are
// formed in MARLIN addressing. Returns false on unsupported type/shape — callers must NOT fall
// back to the legacy dequantizer over repacked buffers (it would read garbled weights).
bool iq_gpu_dequant_to_f16_marlin(uint32_t type, const uint8_t * Wrep, void * dst_f16,
                                  int row0, int n_rows, int n_in, int n_out, float w_scale, void * stream);

// Dense / single-matrix dp4a GEMM for T <= 8 (supports Q6_K and all IQ/K types; optional fused clamped_relu2).
void iq_gpu_launch_dense_dp4a(uint32_t type, const uint8_t * W, const void * xq, const float * xd,
                              float * y, int y_stride, int n_out, int n_in, int T,
                              bool relu2, void * stream);

// Token embedding lookup for Q6_K (replicated across S streams, matching embed_q8_0_kernel / embed_tokens_q8_0_kernel).
void iq_gpu_launch_embed_q6_k(const uint8_t * row_d, float * dst, int E, int S, void * stream);
void iq_gpu_launch_embed_tokens_q6_k(const uint8_t * table_d, uint64_t rb, const int32_t * d_tokens,
                                     float * dst, int E, int S, int T, void * stream);

// Standalone self-test helper (used by nc_test_iq_gpu): quantizes FP32 [rows, n_in] to Q8_0 (int8 xq + float xd) on GPU.
void iq_gpu_quant_x_q8(const float * x, int x_stride, int8_t * xq, float * xd,
                       int n_in, int rows, void * stream);

// Standalone self-test helper: builds CSR grouping (uniq_eids, exp_off, sorted_pairs, d_n_uniq) on GPU.
// Tiled grouped MoE dp4a kernels for prompt reading on CUDA GPUs without WMMA (IQ3_S): up (down = false; y is the
// [pair][n_out] clamped-ReLU^2 output) or down (down = true; y is slot_out, scaled by wts). Same inputs as the
// grouped launchers above.
bool iq_gpu_tiled_supported(uint32_t type);
void iq_gpu_launch_moe_grouped_tiled_dp4a(uint32_t type, bool down, const uint8_t * W, const uint8_t * const * table,
                                          uint64_t expert_stride, int n_in, int n_out, int k, int max_u,
                                          const int32_t * uniq_eids, const int32_t * exp_off,
                                          const int32_t * sorted_pairs, const int32_t * d_n_uniq, const float * wts,
                                          const void * xq, const float * xd, float * y, bool wave_local,
                                          void * stream);
void iq_gpu_group_pairs(const int32_t * ids, int n_pairs, int n_exp,
                        int32_t * uniq_eids, int32_t * exp_off, int32_t * sorted_pairs,
                        int32_t * d_n_uniq, void * stream);

// True if this GPU device supports HIP BF16 WMMA (gfx11xx / gfx12xx on HIP, false elsewhere).
bool iq_gpu_device_has_hip_wmma(int runtime_dev);

// True if this GPU device supports CUDA FP16 WMMA (sm_70+ on CUDA, false elsewhere).
bool iq_gpu_device_has_cuda_wmma(int runtime_dev);

// Backend-agnostic GPU memory/sync helpers for standalone unit tests (CUDA / HIP / SYCL).
int    iq_gpu_device_count();
void   iq_gpu_set_device(int dev);
void * iq_gpu_alloc(size_t bytes);
void   iq_gpu_free(void * ptr);
void   iq_gpu_h2d(void * dst, const void * src, size_t bytes);
void   iq_gpu_d2h(void * dst, const void * src, size_t bytes);
void   iq_gpu_sync();

}  // namespace nc
