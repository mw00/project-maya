// maya-ds4 on Intel Xe2 (Arc Pro B70): the prompt's FP16 products on the XMX engines through joint_matrix.
// cuBLAS's column-major cublasGemmEx(OP_T, OP_N, m, n, k, W [m][k] ld lda, X [n][k] ld ldb, Y [n][m] ld ldc), FP16
// inputs, F32 out, beta 0 - the form every chunk-path call of ds4 takes (gemm(), fat_gate_up, fat_down) - as
// Y[n][m] = alpha * sum_k X[n][k] W[m][k].  The products are exact in F32; the sums are the XMX engine's, F32, in its
// own order (the compat layer's kernels sum in the order of k: the bits differ, the rule's value does not).
// joint_matrix on the B70 (measured with a probe of the extension): fp16 x fp16 ->
// fp32, A 8 x 16, B 16 x 16, sub-group 16.  A sub-group owns an SN x SM patch of Y (SN / 8 A tiles of X's rows, SM / 16
// B tiles of W's rows read column-major), a work-group WN x WM sub-groups.  Rows of X past n: checked loads and
// stores.  Taken where m % SM == 0 and k % 16 == 0 (all of Maya-XS's shapes); else the caller's path.
#pragma once
#include <sycl/sycl.hpp>
#include <cublas_v2.h>

#include <cstdlib>

namespace maya::sycl_compat::ds4 {

namespace xjm = sycl::ext::oneapi::experimental::matrix;
namespace xjmi = sycl::ext::intel::experimental::matrix;

template <int SN, int SM, int WN, int WM>
struct XmxGemmKernel;

// DS4_XMX_GEMM=0: off (the compat layer's kernels); default on
inline bool xmx_gemm_on() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_XMX_GEMM");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

template <int SN = 32, int SM = 32, int WN = 2, int WM = 2>
inline bool xmx_gemm_f16(sycl::queue& q, int m, int n, int k, float alpha, const sycl::half* W, int lda,
                         const sycl::half* X, int ldb, float* Y, int ldc) {
    if (m <= 0 || n <= 0) return true;
    if (m % SM != 0 || k % 16 != 0 || k <= 0) return false;
    constexpr int TA = SN / 8, TB = SM / 16, SG = 16;
    const size_t gn = ((size_t) n + SN * WN - 1) / (SN * WN), gm = ((size_t) m + SM * WM - 1) / (SM * WM);
    q.parallel_for<XmxGemmKernel<SN, SM, WN, WM>>(
        sycl::nd_range<2>({gn * WN, gm * WM * SG}, {(size_t) WN, (size_t) WM * SG}),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const int n0 = (int) it.get_global_id(0) * SN;
            const int m0 = (int) (it.get_global_id(1) / SG) * SM;
            if (n0 >= n || m0 >= m) return;   // (a whole sub-group: no joint_matrix call is split)
            xjm::joint_matrix<sycl::sub_group, float, xjm::use::accumulator, 8, 16> acc[TA][TB];
            for (int a = 0; a < TA; ++a)
                for (int b = 0; b < TB; ++b) xjm::joint_matrix_fill(sg, acc[a][b], 0.0f);
            auto xg = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                const_cast<sycl::half*>(X));
            auto wg = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                const_cast<sycl::half*>(W));
            for (int k0 = 0; k0 < k; k0 += 16) {
                xjm::joint_matrix<sycl::sub_group, sycl::half, xjm::use::a, 8, 16, xjm::layout::row_major> ta[TA];
                xjm::joint_matrix<sycl::sub_group, sycl::half, xjm::use::b, 16, 16, xjm::layout::col_major> tb[TB];
                for (int a = 0; a < TA; ++a)
                    xjmi::joint_matrix_load_checked(sg, ta[a], xg, (size_t) ldb, (size_t) n, (size_t) k,
                                                    (size_t) (n0 + 8 * a), (size_t) k0);
                for (int b = 0; b < TB; ++b)
                    xjm::joint_matrix_load(sg, tb[b], wg + (size_t) (m0 + 16 * b) * lda + k0, (size_t) lda);
                for (int a = 0; a < TA; ++a)
                    for (int b = 0; b < TB; ++b) xjm::joint_matrix_mad(sg, acc[a][b], ta[a], tb[b], acc[a][b]);
            }
            auto yg = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(Y);
            for (int a = 0; a < TA; ++a)
                for (int b = 0; b < TB; ++b) {
                    if (alpha != 1.0f) xjm::joint_matrix_apply(sg, acc[a][b], [=](float& v) { v *= alpha; });
                    xjmi::joint_matrix_store_checked(sg, acc[a][b], yg, (size_t) ldc, xjm::layout::row_major,
                                                     (size_t) n, (size_t) m, (size_t) (n0 + 8 * a),
                                                     (size_t) (m0 + 16 * b));
                }
        });
    return true;
}

// cublasGemmEx for maya-ds4's sources on Intel (the macro below): the XMX product where the call has its form -
// OP_T / OP_N, FP16 x FP16 -> F32, beta 0, m % 32 == 0, k % 16 == 0 - unless DS4_XMX_GEMM=0; every other call as before
inline cublasStatus_t gemm_ex(cublasHandle_t h, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
                              const void* alpha, const void* A, cudaDataType a_type, int lda, const void* B,
                              cudaDataType b_type, int ldb, const void* beta, void* C, cudaDataType c_type, int ldc,
                              cublasComputeType_t ct, cublasGemmAlgo_t algo) {
    if (xmx_gemm_on() && ta == CUBLAS_OP_T && tb == CUBLAS_OP_N && a_type == CUDA_R_16F && b_type == CUDA_R_16F &&
        c_type == CUDA_R_32F && *(const float*) beta == 0.0f &&
        xmx_gemm_f16(::maya::sycl_compat::queue_of(h->s), m, n, k, *(const float*) alpha, (const sycl::half*) A, lda,
                     (const sycl::half*) B, ldb, (float*) C, ldc))
        return CUBLAS_STATUS_SUCCESS;
    return ::cublasGemmEx(h, ta, tb, m, n, k, alpha, A, a_type, lda, B, b_type, ldb, beta, C, c_type, ldc, ct, algo);
}

}  // namespace maya::sycl_compat::ds4

#define cublasGemmEx ::maya::sycl_compat::ds4::gemm_ex
