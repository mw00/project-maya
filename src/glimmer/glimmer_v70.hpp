#pragma once
// engine/src/glimmer/glimmer_v70.hpp - Q4_K weights in 16-row tiles for Volta (sm_70)
//
// A tile holds one 256-element superblock of 16 consecutive rows in 2304 bytes, the size of 16 GGUF blocks:
//   [0, 256)                 the 16 block headers (d, dmin, scales), 16 bytes a row
//   [256 + 256 u, +256)      qs bytes [16 u, 16 u + 16) of each of the 16 rows, u = 0..7
// Tiles follow in (row tile, superblock) order. A warp that works on 16 rows then reads whole 256-byte lines, where the
// GGUF row order gave it 16 bytes from each of 16 rows 144 * n_sb bytes apart.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace strata::glimmer::v70 {

// Shape and device check (sm_70, n_in % 256 == 0, n_out % 16 == 0). GLIMMER_PACK_Q4K=0 keeps the GGUF layout.
bool pack_supported(int dev, int ggml_type, int n_in, int n_out);

// Host-side repack. False (dst undefined) when a scale is too large for the f16 multipliers of the block kernel.
bool pack_q4k(const uint8_t* src, uint8_t* dst, int n_in, int n_out);

// f32 -> f16 with every group of four k stored as 0, 2, 1, 3: the order in which q4k_block unpacks nibbles.
void to_f16_perm(const float* x, __half* dst, int total, cudaStream_t s);

// y_i[c * n_i + row] = W_i x_c for 1..4 packed matrices that share x (x: to_f16_perm, [T][n_in]), T = 2..16.
void q4k_block(int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T,
               cudaStream_t s);

// The same for T >= 17, up to 128 columns a pass over the weights. Beats q4k_dequant_f16 + cuBLAS for short prompts.
void q4k_wide(int nseg, const void* const* w, float* const* y, const int* n_out, const __half* x, int n_in, int T,
              cudaStream_t s);

// y_i = W_i x for 1..4 packed matrices that share one q8_1 input.
void q4k_vec(int nseg, const void* const* w, float* const* y, const int* n_out, const void* x_q8_1, int n_in,
             cudaStream_t s);

// act = swish(W_gate x) * (W_up x).
void q4k_vec_swiglu(const void* w_gate, const void* w_up, const void* x_q8_1, float* act, int n_in, int n_out,
                    cudaStream_t s);

// Packed weights to a row-major f16 matrix [n_out][n_in] (prompt chunks, before the cuBLAS GEMM).
void q4k_dequant_f16(const void* w, __half* dst, int n_in, int n_out, cudaStream_t s);

}  // namespace strata::glimmer::v70
