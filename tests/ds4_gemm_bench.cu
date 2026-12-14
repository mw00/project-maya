// tests/ds4_gemm_bench.cu - the prompt chunk's FP16 products (gemm(), fat_gate_up, fat_down in ds4_model.cu: cuBLAS's
// GemmEx OP_T / OP_N, FP16 in, F32 out, beta 0) at Maya-XS's shapes on one GPU, synthetic values: the compat layer's
// product (include/maya/sycl_compat/cublas_v2.h: what the Intel build runs) against joint_matrix on the XMX engines
// (include/maya/sycl_compat/ds4/ds4_xmx_gemm.h), ms and TFLOP/s each, and each against float64 on sampled elements.
// Intel build only.  Needs a GPU, no model.
#include <cublas_v2.h>
#include <cuda_fp16.h>

#include "ds4_xmx_gemm.h"

#undef cublasGemmEx   // (here: the compat layer's product itself, against the XMX one)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#define CU(x)                                                                                                   \
    do {                                                                                                        \
        cudaError_t e_ = (x);                                                                                   \
        if (e_ != cudaSuccess) {                                                                                \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                    \
            std::exit(2);                                                                                       \
        }                                                                                                       \
    } while (0)

namespace {
std::mt19937 rng(20261212);
}

int main() {
    namespace xs = maya::sycl_compat::ds4;
    cudaStream_t s;
    CU(cudaStreamCreate(&s));
    cublasHandle_t h;
    cublasCreate(&h);
    cublasSetStream(h, s);
    sycl::queue& q = maya::sycl_compat::queue_of(s);
    std::printf("%s\n", maya::sycl_compat::product_path().line.c_str());
    // (what, m = W's rows, n = X's rows (tokens), k)
    const struct { const char* what; int m, n, k; } shapes[] = {
        {"wq_a, chunk 512", 1280, 512, 5120},     {"wkv, chunk 512", 512, 512, 5120},
        {"wq_b, chunk 512", 32768, 512, 1280},    {"wo_a (one group), 512", 1024, 512, 4096},
        {"wo_b, chunk 512", 5120, 512, 8192},     {"shared s1, chunk 512", 2304, 512, 5120},
        {"shared s2, chunk 512", 5120, 512, 2304}, {"fat gate|up, 64 rows", 4608, 64, 5120},
        {"fat gate|up, 200 rows", 4608, 200, 5120}, {"fat gate|up, 1024 rows", 4608, 1024, 5120},
        {"fat down, 64 rows", 5120, 64, 2304},     {"fat down, 200 rows", 5120, 200, 2304},
        {"fat down, 1024 rows", 5120, 1024, 2304}, {"wq_a, slab 2048", 1280, 2048, 5120}};
    size_t maxw = 0, maxx = 0, maxy = 0;
    for (const auto& sh : shapes) {
        maxw = std::max(maxw, (size_t) sh.m * sh.k);
        maxx = std::max(maxx, (size_t) sh.n * sh.k);
        maxy = std::max(maxy, (size_t) sh.m * sh.n);
    }
    std::vector<__half> hw(maxw), hx(maxx);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (auto& v : hw) v = __float2half(u(rng) * 0.05f);
    for (auto& v : hx) v = __float2half(u(rng));
    __half *W, *X;
    float *Y1, *Y2;
    CU(cudaMalloc(&W, maxw * 2));
    CU(cudaMalloc(&X, maxx * 2));
    CU(cudaMalloc(&Y1, maxy * 4));
    CU(cudaMalloc(&Y2, maxy * 4));
    CU(cudaMemcpy(W, hw.data(), maxw * 2, cudaMemcpyHostToDevice));
    CU(cudaMemcpy(X, hx.data(), maxx * 2, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CU(cudaEventCreate(&e0));
    CU(cudaEventCreate(&e1));
    const float one = 1.0f, zero = 0.0f;
    for (const auto& sh : shapes) {
        const int m = sh.m, n = sh.n, k = sh.k;
        auto plain = [&] {
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, W, CUDA_R_16F, k, X, CUDA_R_16F, k, &zero, Y1,
                         CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        };
        auto xmx = [&] {
            if (!xs::xmx_gemm_f16(q, m, n, k, 1.0f, (const sycl::half*) W, k, (const sycl::half*) X, k, Y2, m)) {
                std::fprintf(stderr, "xmx_gemm_f16 refused %d %d %d\n", m, n, k);
                std::exit(3);
            }
        };
        float ms[2];
        for (int w = 0; w < 2; ++w) {
            const int iters = 5;
            w == 0 ? plain() : xmx();   // (the JIT)
            CU(cudaStreamSynchronize(s));
            CU(cudaEventRecord(e0, s));
            for (int i = 0; i < iters; ++i) w == 0 ? plain() : xmx();
            CU(cudaEventRecord(e1, s));
            CU(cudaEventSynchronize(e1));
            CU(cudaEventElapsedTime(&ms[w], e0, e1));
            ms[w] /= iters;
        }
        std::vector<float> y1((size_t) m * n), y2((size_t) m * n);
        CU(cudaMemcpy(y1.data(), Y1, y1.size() * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(y2.data(), Y2, y2.size() * 4, cudaMemcpyDeviceToHost));
        double w1 = 0, w2 = 0, rr = 0, d12 = 0;
        for (int i = 0; i < 4096; ++i) {
            const int r = (int) (rng() % (unsigned) n), c = (int) (rng() % (unsigned) m);
            double want = 0;
            for (int j = 0; j < k; ++j)
                want += (double) __half2float(hx[(size_t) r * k + j]) * __half2float(hw[(size_t) c * k + j]);
            const size_t i1 = (size_t) r * m + c;
            w1 = std::max(w1, std::fabs(y1[i1] - want));
            w2 = std::max(w2, std::fabs(y2[i1] - want));
            d12 = std::max(d12, (double) std::fabs(y1[i1] - y2[i1]));
            rr += want * want;
        }
        const double rms = std::sqrt(rr / 4096), fl = 2.0 * m * n * k;
        size_t same = 0;
        for (size_t i = 0; i < y1.size(); ++i) same += std::memcmp(&y1[i], &y2[i], 4) == 0;
        std::printf("%-24s m %5d n %4d k %4d: compat %8.3f ms %6.2f TFLOP/s | xmx %7.3f ms %6.2f TFLOP/s (x%.1f) | "
                    "vs float64 max/rms compat %.1e xmx %.1e; bit-equal %.1f%%\n",
                    sh.what, m, n, k, ms[0], fl / ms[0] * 1e-9, ms[1], fl / ms[1] * 1e-9, ms[0] / ms[1], w1 / rms,
                    w2 / rms, 100.0 * same / y1.size());
    }
    // wo_a as layer_chunk calls it (ds4_model.cu:20377): group gi's columns of o16 (ld HQ = 32768, offset gi * 4096)
    // into oa (ld OG * o_lora = 8192, offset gi * 1024) - strided, offset operands: XMX against compat, bit for bit
    // apart from the sums' order, so compared against float64
    {
        const int m = 1024, n = 64, k = 4096, ldx = 32768, ldy = 8192, gi = 3;
        __half* Xs;
        float *Ya, *Yb;
        std::vector<__half> hxs((size_t) n * ldx);
        for (auto& v : hxs) v = __float2half(u(rng));
        CU(cudaMalloc(&Xs, hxs.size() * 2));
        CU(cudaMalloc(&Ya, (size_t) n * ldy * 4));
        CU(cudaMalloc(&Yb, (size_t) n * ldy * 4));
        CU(cudaMemcpy(Xs, hxs.data(), hxs.size() * 2, cudaMemcpyHostToDevice));
        CU(cudaMemset(Ya, 0, (size_t) n * ldy * 4));
        CU(cudaMemset(Yb, 0, (size_t) n * ldy * 4));
        cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &one, W, CUDA_R_16F, k, Xs + gi * 4096, CUDA_R_16F, ldx, &zero,
                     Ya + gi * 1024, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        xs::xmx_gemm_f16(q, m, n, k, 1.0f, (const sycl::half*) W, k, (const sycl::half*) (Xs + gi * 4096), ldx,
                         Yb + gi * 1024, ldy);
        CU(cudaStreamSynchronize(s));
        std::vector<float> ya((size_t) n * ldy), yb((size_t) n * ldy);
        CU(cudaMemcpy(ya.data(), Ya, ya.size() * 4, cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(yb.data(), Yb, yb.size() * 4, cudaMemcpyDeviceToHost));
        double wa = 0, wb = 0, rr = 0;
        size_t outside = 0;
        for (int r = 0; r < n; ++r)
            for (int c = 0; c < ldy; ++c) {
                const size_t i = (size_t) r * ldy + c;
                if (c < gi * 1024 || c >= gi * 1024 + m) {
                    outside += ya[i] != 0.0f || yb[i] != 0.0f;
                    continue;
                }
                double want = 0;
                for (int j = 0; j < k; ++j)
                    want += (double) __half2float(hxs[(size_t) r * ldx + gi * 4096 + j]) *
                            __half2float(hw[(size_t) (c - gi * 1024) * k + j]);
                wa = std::max(wa, std::fabs(ya[i] - want));
                wb = std::max(wb, std::fabs(yb[i] - want));
                rr += want * want;
            }
        const double rms = std::sqrt(rr / ((double) n * m));
        std::printf("wo_a strided, offset (group 3, 64 rows): vs float64 max/rms compat %.1e xmx %.1e; written outside "
                    "the group's columns: %zu %s\n", wa / rms, wb / rms, outside,
                    outside == 0 && wb / rms < 1e-4 ? "ok" : "FAIL");
    }
    return 0;
}
