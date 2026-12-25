// Intel GPUs, Linux: oneMKL's products for maya's Intel engines, as a library of its own beside the engine
// (libmaya-onemkl.so).  The engine links no oneMKL - on Linux a program linked against a shared library does not
// start without it - and loads this file before its first product when oneMKL's libraries are found
// (include/maya/sycl_compat/cublas_v2.h: onemkl_load).  One function: the compat layer's gemm_mkl, compiled here
// with oneMKL's headers.  Built only where the build found oneMKL (CMake: MAYA_SYCL_ONEMKL).
#if defined(MAYA_USE_SYCL) && defined(MAYA_SYCL_ONEMKL)
#include <cublas_v2.h>

extern "C" __attribute__((visibility("default"))) bool maya_onemkl_gemm(
        void* q, bool at, size_t M, size_t N, size_t K, float alpha, const void* A, int type, size_t la,
        size_t a_stride, const void* B, size_t lb, size_t b_stride, float beta, void* C, int c_type, size_t lc,
        size_t c_stride, size_t batch) {
    return maya::sycl_compat::gemm_mkl(*(sycl::queue*) q, at, M, N, K, alpha, A, type, la, a_stride, B, lb, b_stride,
                                       beta, C, c_type, lc, c_stride, batch);
}
#endif
