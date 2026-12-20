// include/strata/kernels/dense_i8_tc.hpp - Clean-room MIT INT8 Tensor Core dense GEMM (sm_80+: RTX 3090 & RTX 5090).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Direct quantized INT8 Tensor Core GEMM (mma.sync.aligned.m16n8k32 / m16n8k16 .s32.s8.s8.s32) for GGUF dense
// projections (Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23):
//   1. Decode / speculative verify (`dense_i8_tc_mmvq`): consumes `block_q8_1` activations directly for T = 1..16
//      tokens in a single Tensor Core pass (no 4-col slicing, no scalar __dp4a loops), matching native_mmvq math.
//   2. Prompt prefill (`dense_i8_tc_prefill`): quantizes FP16 activations into scratch `block_q8_1` and streams
//      quantized weights directly into INT8 Tensor Cores without global FP16 weight dequantization round-trips.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels {

/// True when the current CUDA device supports INT8 Tensor Core dense GEMM (sm_80+, non-HIP).
bool dense_i8_tc_supported();

/// True when `ggml_type` is supported by dense_i8_tc (Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23).
bool dense_i8_tc_type_ok(int ggml_type) noexcept;

/// True when STRATA_DENSE_I8_TC is enabled for decode verify (default ON on sm_80+ for T >= 4; =0 disables).
bool dense_i8_tc_decode_enabled();

/// True when STRATA_PREFILL_DENSE_I8_TC is enabled for prompt prefill (default ON on sm_80+; =0 disables).
bool dense_i8_tc_prefill_enabled();

/// Decode / verify multi-token INT8 TC GEMM: Y[T, n_out] = X_q8_1[T, n_in/32] * W[n_out, n_in]^T.
/// `T` in [1..128], `n_in` multiple of 32 (Q8_0) or 256 (Q4_K/Q5_K/Q6_K/IQ4_XS).
/// Returns true if launched; false if caller should fall back to `native_mmvq`.
bool dense_i8_tc_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int T, void* stream);

/// CUDA sm_80+ 0.000000-ULP exact-tree INT8 Tensor Core GEMM (Q8_0 & Q6_K, T=1..128):
/// bit-identical IEEE-754 output to T=1 native_mmvq (SmallTraits<Q80Block, 8> / Q6KTraits).
bool dense_i8_tc_mmvq_exact_cuda(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                 int n_in, int n_out, int T, void* stream);

/// Verify policy for T<=8: FUSE override or nv8211 default, unless K512 is disabled.
bool dense_i8_tc_q8_small_fuse_enabled();

struct DenseI8TcQ8Out {
    const void* weights;
    float* y;
    int n_out;
};

/// Multi-output Q8_0 INT8 TC GEMM (2 or 3 matrices sharing the same `x_q8_1`, T in [1..8], n_in % 512 == 0).
/// Each output's `n_out` must be a positive multiple of 16 and `weights` 16-byte aligned.
/// Returns true if launched; false if unsupported (caller falls back to separate calls).
bool dense_i8_tc_q8_multi_mmvq(const void* x_q8_1, int n_in, int T, const DenseI8TcQ8Out* outs, int n_outs,
                               void* stream);

#define STRATA_HAVE_DENSE_I8_TC_MULTI 1
/// Multi-output Q8_0 INT8 TC GEMM sharing one quantized activation read across 2 or 3 weight matrices
/// (e.g. GDN wqkv+wg or QSA wq+wk+wv at T=17..64). Pass w2=nullptr, y2=nullptr, n_out2=0 for 2-output fusion.
/// Returns true if launched; false if caller should fall back to separate `native_mmvq` calls.
bool dense_i8_tc_q8_multi_mmvq(
    int ggml_type, const void* x_q8_1, int n_in, int T,
    const void* w0, float* y0, int n_out0,
    const void* w1, float* y1, int n_out1,
    const void* w2, float* y2, int n_out2,
    void* stream);

/// R9700 (gfx1201) 0-ULP exact-tree INT8 WMMA GEMV (IQ4_XS, Q8_0): bit-identical IEEE-754 output to T=1 native_mmvq!
bool dense_i8_tc_mmvq_exact_r97(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int T, void* stream);
bool dense_i8_tc_mmvq_pair_exact_r97(int ggml_type, const void* w1, const void* w2, const void* x_q8_1,
                                     float* y1, float* y2, int n_in, int n_out, int T, void* stream);

/// R9700 (gfx1201) horizontal multi-segment INT8 WMMA fusion (2 or 3 matrices sharing x_q8_1, T=4..32 single-pass!).
struct DenseI8SegR97 {
    int ggml_type = 0;
    const void* weights = nullptr;
    float* out = nullptr;
    int n_out = 0;
};
bool dense_i8_tc_mmvq_multi_r97(const DenseI8SegR97* segs, int n_segs, const void* x_q8_1,
                                int n_in, int T, void* stream);

/// Required scratch bytes for `dense_i8_tc_prefill` (holds quantized `block_q8_1` rows for `T` tokens of width `K`).
size_t dense_i8_tc_prefill_scratch_bytes(int64_t T, int64_t K);

#ifdef STRATA_RTX30_CUDA
/// Explicit status separating pre-launch unsupport from CUDA launch failures (never mask launch errors as fallback).
enum class DenseI8PrefillStatus : int {
    Unsupported = 0,
    Submitted = 1,
    CudaError = 2,
};

/// Quantize contiguous FP16 activations `X_f16[T, K]` into `block_q8_1` buffer `xq_out` (`xq_bytes` >= `dense_i8_tc_prefill_scratch_bytes(T, K)`).
DenseI8PrefillStatus dense_i8_tc_prefill_quantize_x(const uint16_t* X_f16, int64_t T, int64_t K,
                                                    void* xq_out, size_t xq_bytes, void* stream);

/// Prompt prefill INT8 TC GEMM consuming pre-quantized `block_q8_1` activations `xq` (for shared-input reuse across
/// projections sharing one proven-identical normalized activation buffer within the same hyper-connection step).
DenseI8PrefillStatus dense_i8_tc_prefill_from_q8(const void* xq, int ggml_type, const void* W_blocks, float* Y,
                                                 int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                                 void* stream);

/// Prompt prefill INT8 TC GEMM with explicit status separation (Unsupported vs Submitted vs CudaError).
DenseI8PrefillStatus dense_i8_tc_prefill_ex(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                                            int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                            void* scratch, size_t scratch_bytes, void* stream);

#endif  // STRATA_RTX30_CUDA
/// Prompt prefill INT8 TC GEMM: Y[T, N] (stride `ldy`) = beta * Y + X_f16[T, K] * W_blocks[N, K]^T.
/// Uses `scratch` (at least `dense_i8_tc_prefill_scratch_bytes(T, K)` bytes, e.g. Gemm's existing FP16 scratch).
/// Returns true if launched; false if caller should fall back to `dequant_f16 + cuBLAS`.
bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream);

}  // namespace strata::kernels
