#pragma once
// engine/src/glimmer/glimmer_tiles70.hpp - low-bit GGUF weights in 16-row tiles for Volta (sm_70)
//
// The formats of mixed low-bit files (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, Q2_0, Q2_K, IQ3_XXS, IQ3_S, Q3_K, IQ4_XS, Q8_0),
// repacked at load without loss. A tile holds one 256-element superblock of 16 consecutive rows as 256-byte lines, 16 bytes
// a row: one or two header lines (scales, high index bits), then the payload of elements 0..127 and of 128..255. Signs, bit
// planes and pairs are ordered so that a shift and a mask give two weights as f16 subnormals. (Q4_K: glimmer_v70.hpp.)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::tiles70 {

enum Kind : int { kNone = 0, kIQ3S, kIQ3XXS, kIQ2S, kIQ2XS, kIQ2XXS, kQ3K, kQ2K, kIQ4XS, kIQ1, kQ8 };

// The tile format of a GGUF type, kNone when it has none, the shape does not fit (n_in % 256, n_out % 16) or the GPU is not
// sm_70. GLIMMER_TILES70=0 turns the formats off.
Kind kind_of(int dev, int ggml_type, int n_in, int n_out);
size_t packed_bytes(Kind k, int n_in, int n_out);

// Host-side repack. False (dst undefined) when a scale is outside the f16 range of the kernels.
bool pack(Kind k, int ggml_type, const uint8_t* src, uint8_t* dst, int n_in, int n_out);

// y_i[c * n_i + row] = W_i x_c for 1..4 matrices of one kind that share x (v70::to_f16_perm order, [T][n_in]), T = 1..16.
void block(Kind k, int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T,
           cudaStream_t s);

// Row-major f16 [n_out][n_in] of W * kDequantScale (prompt chunks, before the cuBLAS GEMM).
constexpr float kDequantScale = 1.0f / 64.0f;
void dequant_f16(Kind k, const void* w, __half* dst, int n_in, int n_out, cudaStream_t s);

}  // namespace strata::glimmer::tiles70
