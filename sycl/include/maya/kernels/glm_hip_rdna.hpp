#pragma once

#define DPCT_PROFILING_ENABLED
#include <sycl/sycl.hpp>
#include <dpct/dpct.hpp>
#include <cstdint>

namespace maya::kernels::glm_hip_rdna {

#if defined(MAYA_USE_HIP)

// True when stock rocBLAS has Tensile libraries for the current device's arch (and MAYA_GLM_RDNA_GEMM is not forcing
// built-in WMMA GEMMs). False on e.g. gfx1100 on a ROCm install carrying gfx1151 libraries only.
bool hip_blas_ok();

// True when built-in RDNA3/4 WMMA GEMMs should be used on the current HIP device (default on when !hip_blas_ok(), or
// on gfx11/gfx12 when MAYA_GLM_RDNA_GEMM is unset/1 and hipBLASLt tuning is not active; MAYA_GLM_RDNA_GEMM=0 forces off).
bool use_rdna_gemm(bool has_hipblaslt_tuning = false);

// Y[b][t][n] = beta * Y + alpha * sum_k W16[b][n][k] * X16[b][t][k] (OP_T, OP_N in col-major).
// out_f16 = true writes __half (uint16_t) into Y; otherwise float.
bool gemm_f16_tn(const uint16_t* W, int ldW, int N, int K,
                 const uint16_t* X, int ldX, int T,
                 void* Y, int ldY, bool out_f16,
                 float alpha, float beta, cudaStream_t s,
                 int batch = 1, long long strideW = 0, long long strideX = 0, long long strideY = 0);

// Y[b][t][n] = beta * Y + alpha * sum_k bf16(W[b][n][k]) * X[b][t][k] (exact FP32 accumulation, no W widening buffer).
bool gemm_bf16_f32_tn(const uint16_t* W_bf16, int ldW, int N, int K,
                      const float* X, int ldX, int T,
                      float* Y, int ldY,
                      float alpha, float beta, cudaStream_t s,
                      int batch = 1, long long strideW = 0, long long strideX = 0, long long strideY = 0);

// Y[b][t][n] = beta * Y + alpha * sum_k W[b][n][k] * X[b][t][k] (FP32 inputs and output).
bool gemm_f32_tn(const float* W, int ldW, int N, int K,
                 const float* X, int ldX, int T,
                 float* Y, int ldY,
                 float alpha, float beta, cudaStream_t s,
                 int batch = 1, long long strideW = 0, long long strideX = 0, long long strideY = 0);

#else

inline bool hip_blas_ok() { return true; }
inline bool use_rdna_gemm(bool = false) { return false; }
inline bool gemm_f16_tn(const uint16_t *, int, int, int, const uint16_t *, int,
                        int, void *, int, bool, float, float, dpct::queue_ptr,
                        int = 1, long long = 0, long long = 0, long long = 0) {
    return false;
}
inline bool gemm_bf16_f32_tn(const uint16_t *, int, int, int, const float *,
                             int, int, float *, int, float, float,
                             dpct::queue_ptr, int = 1, long long = 0,
                             long long = 0, long long = 0) {
    return false;
}
inline bool gemm_f32_tn(const float *, int, int, int, const float *, int, int,
                        float *, int, float, float, dpct::queue_ptr, int = 1,
                        long long = 0, long long = 0, long long = 0) {
    return false;
}

#endif

}  // namespace maya::kernels::glm_hip_rdna
