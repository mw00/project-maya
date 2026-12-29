// src/ds4/ds4_fitq_cpu.hpp - High-speed CPU FITQ 1.0 engine for maya-ds4 (AVX-512 VNNI / AVX-512 BW / AVX2 / scalar).
//
// Computes CPU-offloaded FITQ routed experts (and general FITQ matmuls) with bit-exact int32 dot products matching
// the GPU INT8 IMMA/dp4a fast path:
//   - Input rotation (in_signs + FWHT + A8 symmetric quantization) shared across all experts picking the same token
//   - Pure-SIMD 16-row strip decode + dot product (decode-once across up to 8 verify-window tokens)
//   - Fused clamped SwiGLU + down projection + expert output finalization
#pragma once

#include "ds4_fitq_format.hpp"

#include <cstdint>
#include <vector>

namespace maya::ds4::fitq {

/// Active CPU SIMD tier name ("avx512+vnni", "avx512", "avx2", or "scalar").
const char* cpu_tier_name();
/// Numeric tier: 3 = avx512+vnni, 2 = avx512, 1 = avx2, 0 = scalar.
int cpu_tier();

/// Rotate and symmetrically quantize one F32 input row x[0..K-1] to int8 a_q[0..K-1] + scale + xsum.
/// scratch must hold at least K floats.
void cpu_rot_quant_row(const float* x, int32_t K, int32_t rot_in, const uint32_t* in_signs, int32_t in_bit_off,
                       float* scratch, int8_t* a_q, float& scale, int32_t& xsum);

/// Finalize one 128-row output block: dequantize int32 acc[0..127] with fp16 s_row, apply rot_out FWHT + out_signs.
void cpu_finalize_blk128(const FitqMatDesc& m, int32_t r0, const int32_t* acc, float xs, int32_t xm, float* out128);

/// Clamped SwiGLU: act[i] = silu(min(g[i], lim)) * clamp(u[i], -lim, lim) (SIMD-accelerated when available).
void cpu_swiglu_clamp(const float* g, const float* u, float* act, int32_t n, float lim);

/// Compute exact int32 dot products for one 16-row FITQ strip across nt quantized input rows:
///   acc_out[t * 16 + r] = sum_{c=0..K-1} uint8(W[r, c]) * int8(a_q[t * K + c])
void cpu_strip_dot(int8_t code, const uint8_t* strip_data, int64_t K, const int8_t* a_q,
                   const int32_t* xsum, int64_t nt, int32_t* acc_out);

/// Compute y[t, 0..N-1] = W * x[t] for nt input rows using the A8 fast path (bit-identical to GPU IMMA/dp4a).
/// If pre_aq != nullptr, uses pre-rotated/quantized inputs (pre_aq[nt*K], pre_scale[nt], pre_xsum[nt]).
void cpu_mat_a8(const FitqMatDesc& m, const float* x, int64_t ldx, int32_t nt, float* y, int64_t ldy,
                const int8_t* pre_aq = nullptr, const float* pre_scale = nullptr, const int32_t* pre_xsum = nullptr);

/// Compute one routed FITQ expert (gate, up -> clamped SwiGLU -> down) for nt tokens sharing this expert.
/// blob points to the contiguous host FITQ expert blob (layout in lay), or explicit per-role descriptors via cpu_expert_desc.
/// pre_aq/pre_scale/pre_xsum: optional pre-rotated gate_up inputs (when gate & up share layer in_signs).
/// out[t * ldy + 0..D-1] receives the expert's output vector for token t (not yet weighted by routing weight).
struct CpuExpertScratch {
    std::vector<float>   rot_buf;
    std::vector<int8_t>  xq;
    std::vector<float>   xs;
    std::vector<int32_t> xm;
    std::vector<int32_t> acc_g, acc_u, acc_d;
    std::vector<float>   yg, yu, act, yd;
    std::vector<int8_t>  hq;
    std::vector<float>   hs;
    std::vector<int32_t> hm;
};

void cpu_expert_blob(const FitqExpertLayout& lay, const uint8_t* blob, int32_t D, int32_t FF, float limit,
                     const float* const* x_rows, int32_t nt, float* const* y_rows, CpuExpertScratch& scr,
                     const int8_t* pre_aq = nullptr, const float* pre_scale = nullptr,
                     const int32_t* pre_xsum = nullptr);

/// Same as cpu_expert_blob, taking 3 explicit FitqMatDesc (gate, up, down) — enables zero-copy mmap execution
/// straight from model.fitq without assembling an intermediate contiguous blob!
void cpu_expert_mats(const FitqMatDesc& mg, const FitqMatDesc& mu, const FitqMatDesc& md, float limit,
                     const float* const* x_rows, int32_t nt, float* const* y_rows, CpuExpertScratch& scr,
                     const int8_t* pre_aq = nullptr, const float* pre_scale = nullptr,
                     const int32_t* pre_xsum = nullptr);

/// Canonical FP32 reference matmul (for unit tests verifying A8 accuracy and TP4 exactness).
void cpu_mat_canon_f32(const FitqMatDesc& m, const float* x, int64_t ldx, int32_t nt, float* y, int64_t ldy);

}  // namespace maya::ds4::fitq
