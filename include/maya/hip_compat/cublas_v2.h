#pragma once
// hipBLAS 2.x (ROCm 6.x) keeps the hipDataType / hipblasComputeType_t GemmEx API behind HIPBLAS_V2 (ROCm 7's
// hipBLAS 3 has it by default): opt in before the header, as a distribution's ROCm 6 (Debian's 6.4) needs it.
// (a hipBLAS without the version header builds as before: no version, so neither ROCm 6 branch below)
#if defined(__has_include)
#if __has_include(<hipblas/hipblas-version.h>)
#include <hipblas/hipblas-version.h>
#endif
#endif
#if defined(hipblasVersionMajor) && hipblasVersionMajor < 3 && !defined(HIPBLAS_V2)
#define HIPBLAS_V2
#endif
#include <hipblas/hipblas.h>
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_16F HIPBLAS_COMPUTE_16F   // (tests/iq_set_bench.cu's F16 GEMM)
// (F32 products in TF32 where the GPU has it - maya-hy4's vision attention; on AMD plain F32, the same or better)
#define CUBLAS_COMPUTE_32F_FAST_TF32 HIPBLAS_COMPUTE_32F
#define CUBLAS_COMPUTE_32F_PEDANTIC HIPBLAS_COMPUTE_32F   // (maya-ik2: FP32 without TF32 - what hipBLAS does anyway)
#define cublasComputeType_t hipblasComputeType_t
#define CUBLAS_DEFAULT_MATH HIPBLAS_DEFAULT_MATH
// cuBLAS' pedantic mode keeps F32 GEMMs in F32 (no TF32); hipBLAS' default math already does (XF32 is opt-in), and
// HIPBLAS_DEFAULT_MATH exists in every hipBLAS the build supports.
#define CUBLAS_PEDANTIC_MATH HIPBLAS_DEFAULT_MATH
// hipBLAS has no numbered algorithms; only the CUDA branch of cuda_compat/pascal_gemm.hpp picks ALGO6.
#define CUBLAS_GEMM_ALGO6 HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
// hipBLAS selects the available matrix instructions with its default algorithm.
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_32F HIP_R_32F
#define cudaDataType hipDataType
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasGemmAlgo_t hipblasGemmAlgo_t
#define cublasGemmEx hipblasGemmEx
// (the same argument order: hipDataType operands, hipblasStride strides, hipblasComputeType_t; glm-dsa's prompt MLA)
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#define cublasSgemm hipblasSgemm
#define cublasSgemv hipblasSgemv
#define cublasSgemmStridedBatched hipblasSgemmStridedBatched
#define cublasHandle_t hipblasHandle_t
#define cublasSetMathMode hipblasSetMathMode
#define cublasSetStream hipblasSetStream
#if defined(hipblasVersionMajor) && hipblasVersionMajor < 3
// hipBLAS 2.x has no hipblasSetWorkspace: rocBLAS then sizes its own workspace (a no-op, the GEMMs are the same)
static inline hipblasStatus_t maya_hipblas_set_workspace_noop(hipblasHandle_t, void*, size_t) {
    return HIPBLAS_STATUS_SUCCESS;
}
#define cublasSetWorkspace maya_hipblas_set_workspace_noop
#else
#define cublasSetWorkspace hipblasSetWorkspace
#endif
#define cublasStatus_t hipblasStatus_t
