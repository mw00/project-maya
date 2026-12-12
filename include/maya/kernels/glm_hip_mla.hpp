// include/maya/kernels/glm_hip_mla.hpp - HIP-only RDNA3 WMMA MLA split attention, LDS-cached mla_out, and wide BF16 router GEMV.
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace maya::kernels::glm_hip_mla {

#if defined(MAYA_USE_HIP)
bool enabled();

// Fast RDNA3 WMMA / vectorized INT8/FP16 MLA split attention (identical per-token math for T = 1..4).
bool attend_batch(const float* q_abs, int64_t q_stride, const uint16_t* lat,
                  const int* const* cells_ptrs, const int* n_sel_arr, int T,
                  int n_head, int qk_nope, int kv_lora,
                  float* ctx, int64_t ctx_stride, cudaStream_t s, bool lat_q8);

// 0-ULP bit-exact headwise GEMV with LDS-cached input for mla_out (K == 512, R % 32 == 0, ncol = 1..4).
bool mla_out(const float* ctx, int64_t ctx_stride, const uint16_t* wv_b,
             int n_head, int kv_lora, int v_head, int ncol,
             void* out_q8_1, int64_t out_stride_bytes, cudaStream_t s);

// 1-row-per-block (4 warps/row) BF16 router GEMV: saturates all 96 XTX CUs for N=288, K=4096, T=1..4 (T=1 == T=3 exact).
bool router_bf16(const void* W_bf16, const float* X, int64_t x_stride,
                 float* Y, int64_t y_stride, int N, int K, int T, cudaStream_t s);

// Scratch pair (q_abs, ctx) of size 2 * n_head * 512 floats for single-token fast_dsa.
float* scratch_pair(int dev, int n_head);
#else
inline bool enabled() { return false; }
inline bool attend_batch(const float*, int64_t, const uint16_t*, const int* const*, const int*, int,
                         int, int, int, float*, int64_t, cudaStream_t, bool) { return false; }
inline bool mla_out(const float*, int64_t, const uint16_t*, int, int, int, int,
                    void*, int64_t, cudaStream_t) { return false; }
inline bool router_bf16(const void*, const float*, int64_t, float*, int64_t, int, int, int, cudaStream_t) { return false; }
inline float* scratch_pair(int, int) { return nullptr; }
#endif

} // namespace maya::kernels::glm_hip_mla
