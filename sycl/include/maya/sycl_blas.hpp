// sycl/include/maya/sycl_blas.hpp - the SYCL port's answers to cuBLAS calls whose oneMKL form is not the same call.
//
#pragma once
#include <sycl/sycl.hpp>
#include "oneapi/mkl/blas.hpp"
#include <cstdint>

namespace maya::gpuport {
// cublasSgemmStridedBatched over matrices that interleave: a batch over attention heads whose B and C matrices lie
// inside one row of their buffer (GLM's prompt attention: q[t] is n_head * qk_nope rows, head h's at h * qk_nope).
// cuBLAS takes any stride; oneMKL's strided batch refuses one shorter than a matrix's span ("Illegal value supplied
// for parameter stride_c") and computes nothing, which one token hides (the span is then the stride). So the batch
// is one GEMM a matrix, each with the leading dimension it had. Column-major, F32 in and out.
inline void gemm_batch_interleaved(sycl::queue &q, oneapi::mkl::transpose ta, oneapi::mkl::transpose tb,
                                   std::int64_t m, std::int64_t n, std::int64_t k, float alpha, const float *a,
                                   std::int64_t lda, std::int64_t stride_a, const float *b, std::int64_t ldb,
                                   std::int64_t stride_b, float beta, float *c, std::int64_t ldc,
                                   std::int64_t stride_c, std::int64_t batch) {
    for (std::int64_t h = 0; h < batch; ++h)
        oneapi::mkl::blas::column_major::gemm(q, ta, tb, m, n, k, alpha, a + h * stride_a, lda, b + h * stride_b,
                                              ldb, beta, c + h * stride_c, ldc);
}
}  // namespace maya::gpuport
