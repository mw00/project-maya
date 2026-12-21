// tests/hy4_vision_test.cu - unit & GPU kernel calculation tests for Hy4's vision FP16 fallback (src/hy4/hy4_vision.cu):
// 1. IEEE-754 FP16 host conversion & NaN-preserving +/-65504 clamp (+/-Inf -> +/-65504, NaN stays NaN).
// 2. GPU bf16_to_f16_inplace + cublasGemmEx(CUDA_R_16F, CUBLAS_COMPUTE_32F) matrix calculation against a double host ref.
// 3. Odd non-power-of-2 row count (M=49, K=1152, N=3456) matching 224x224 SigLIP patch projections.
// 4. The attention's softmax (src/hy4/hy4_softmax.cuh) against the plain one that reads and writes each row in the card's
//    memory: the same bits for any part of the row held in shared memory, infinities, NaN and large spreads included.
// 5. A Q8_0 or F16 matrix made BF16 on the GPU (src/hy4/hy4_to16.cuh) against the host's: the same bits, for every F16
//    value and for every scale with every int8.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "../src/hy4/hy4_softmax.cuh"
#include "../src/hy4/hy4_to16.cuh"

namespace {

int fails = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++fails;                                                          \
        }                                                                     \
    } while (0)

inline uint16_t f32_bf16_ref(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return (uint16_t) ((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_f32_ref(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

__device__ __forceinline__ float clamp_f16_test(float v) {
    return v > 65504.0f ? 65504.0f : (v < -65504.0f ? -65504.0f : v);
}

__global__ void test_bf16_to_f16_kernel(const uint16_t* src, uint16_t* dst, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float((uint32_t) src[i] << 16);
        dst[i] = __half_as_ushort(__float2half_rn(clamp_f16_test(f)));
    }
}

__global__ void test_pack_f16_kernel(const float* src, uint16_t* dst, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        dst[i] = __half_as_ushort(__float2half_rn(clamp_f16_test(src[i])));
    }
}

void test_clamp_and_nan_preservation() {
    std::vector<float> h_in = {
        0.0f, -0.0f, 1.5f, -3.25f, 65504.0f, -65504.0f,
        1.0e5f, -1.0e5f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };
    std::vector<uint16_t> h_bf(h_in.size());
    for (size_t i = 0; i < h_in.size(); ++i) h_bf[i] = f32_bf16_ref(h_in[i]);

    float* d_in = nullptr;
    uint16_t* d_bf = nullptr;
    uint16_t* d_f16_from_f32 = nullptr;
    uint16_t* d_f16_from_bf = nullptr;
    CHECK(cudaMalloc(&d_in, h_in.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_bf, h_bf.size() * sizeof(uint16_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_f16_from_f32, h_in.size() * sizeof(uint16_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_f16_from_bf, h_bf.size() * sizeof(uint16_t)) == cudaSuccess);

    CHECK(cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_bf, h_bf.data(), h_bf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    test_pack_f16_kernel<<<1, 64>>>(d_in, d_f16_from_f32, h_in.size());
    test_bf16_to_f16_kernel<<<1, 64>>>(d_bf, d_f16_from_bf, h_bf.size());
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<uint16_t> out_f32(h_in.size()), out_bf(h_bf.size());
    CHECK(cudaMemcpy(out_f32.data(), d_f16_from_f32, out_f32.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
          cudaSuccess);
    CHECK(cudaMemcpy(out_bf.data(), d_f16_from_bf, out_bf.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost) ==
          cudaSuccess);

    auto h2f = [](uint16_t bits) -> float {
        __half h;
        std::memcpy(&h, &bits, 2);
        return __half2float(h);
    };

    // Overflow & +/-Inf clamp to +/-65504.0f
    CHECK(h2f(out_f32[6]) == 65504.0f);
    CHECK(h2f(out_f32[7]) == -65504.0f);
    CHECK(h2f(out_f32[8]) == 65504.0f);
    CHECK(h2f(out_f32[9]) == -65504.0f);
    CHECK(h2f(out_bf[6]) == 65504.0f);
    CHECK(h2f(out_bf[7]) == -65504.0f);
    CHECK(h2f(out_bf[8]) == 65504.0f);
    CHECK(h2f(out_bf[9]) == -65504.0f);

    // NaN must stay NaN (never suppressed to +/-65504.0f)
    CHECK(std::isnan(h2f(out_f32[10])));
    CHECK(std::isnan(h2f(out_bf[10])));

    cudaFree(d_in);
    cudaFree(d_bf);
    cudaFree(d_f16_from_f32);
    cudaFree(d_f16_from_bf);
}

void test_fp16_gemm_parity() {
    // Non-power-of-2 rows M=49 (e.g. 7x7 patches), K=1152, N=3456 (wqkv shape in SigLIP)
    const int M = 49, K = 1152, N = 3456;
    std::mt19937 rng(12345);
    std::normal_distribution<float> dist(0.0f, 0.25f);

    std::vector<float> h_x((size_t) M * K);
    std::vector<uint16_t> h_w_bf((size_t) N * K);
    for (float& v : h_x) v = dist(rng);
    for (uint16_t& w : h_w_bf) w = f32_bf16_ref(dist(rng));

    std::vector<double> ref((size_t) M * N, 0.0);
    for (int r = 0; r < M; ++r) {
        for (int c = 0; c < N; ++c) {
            double acc = 0.0;
            const float* xr = h_x.data() + (size_t) r * K;
            const uint16_t* wc = h_w_bf.data() + (size_t) c * K;
            for (int k = 0; k < K; ++k) acc += (double) xr[k] * (double) bf16_f32_ref(wc[k]);
            ref[(size_t) r * N + c] = acc;
        }
    }

    float* d_x = nullptr;
    uint16_t* d_x16 = nullptr;
    uint16_t* d_w_bf = nullptr;
    uint16_t* d_w16 = nullptr;
    float* d_c = nullptr;
    CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_x16, h_x.size() * sizeof(uint16_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_w_bf, h_w_bf.size() * sizeof(uint16_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_w16, h_w_bf.size() * sizeof(uint16_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_c, (size_t) M * N * sizeof(float)) == cudaSuccess);

    CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    CHECK(cudaMemcpy(d_w_bf, h_w_bf.data(), h_w_bf.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess);

    test_pack_f16_kernel<<<(int) ((h_x.size() + 255) / 256), 256>>>(d_x, d_x16, h_x.size());
    test_bf16_to_f16_kernel<<<(int) ((h_w_bf.size() + 255) / 256), 256>>>(d_w_bf, d_w16, h_w_bf.size());

    cublasHandle_t blas = nullptr;
    CHECK(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS);
    const float one = 1.0f, zero = 0.0f;
    const cublasStatus_t st = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, d_w16, CUDA_R_16F, K,
                                           d_x16, CUDA_R_16F, K, &zero, d_c, CUDA_R_32F, N, CUBLAS_COMPUTE_32F,
                                           CUBLAS_GEMM_DEFAULT);
    CHECK(st == CUBLAS_STATUS_SUCCESS);
    CHECK(cudaDeviceSynchronize() == cudaSuccess);

    std::vector<float> h_c((size_t) M * N);
    CHECK(cudaMemcpy(h_c.data(), d_c, h_c.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);

    double d2 = 0.0, r2 = 0.0;
    for (size_t i = 0; i < h_c.size(); ++i) {
        CHECK(std::isfinite(h_c[i]));
        const double diff = (double) h_c[i] - ref[i];
        d2 += diff * diff;
        r2 += ref[i] * ref[i];
    }
    const double rel_l2 = std::sqrt(d2 / (r2 > 1e-30 ? r2 : 1e-30));
    std::printf("  hy4_vision_test FP16 GEMM (M=%d, K=%d, N=%d): status=%d rel_l2=%.6f\n", M, K, N, (int) st,
                rel_l2);
    CHECK(rel_l2 < 5e-3);

    cublasDestroy(blas);
    cudaFree(d_x);
    cudaFree(d_x16);
    cudaFree(d_w_bf);
    cudaFree(d_w16);
    cudaFree(d_c);
}

void test_softmax_bits() {
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    constexpr int kKinds = 11;
    for (int n : {1, 31, 255, 256, 257, 3072, 8160, 8191, 8192, 8193, 14400, 16384}) {
        std::vector<float> in((size_t) n * kKinds);
        for (int k = 0; k < kKinds; ++k) {
            float* r = in.data() + (size_t) k * n;
            const float sd = k == 1 ? 1e3f : k == 2 ? 1e37f : k == 3 ? 1e-40f : k == 4 ? 30.0f : 1.0f;
            for (int i = 0; i < n; ++i) r[i] = k == 5 ? 2.5f : k == 6 ? -inf : nd(rng) * sd;
            if (k == 7) for (int i = 0; i < n; i += 3) r[i] = -inf;
            if (k == 8) r[n / 2] = inf;
            if (k == 9) r[n - 1] = nan;
            if (k == 10) r[n - 1] = 90.0f;   // (the largest value past what is held)
        }
        const size_t b = in.size() * 4;
        float* d = nullptr;
        CHECK(cudaMalloc(&d, b) == cudaSuccess);
        auto out = [&](int held) {
            std::vector<float> o(in.size(), -1.0f);
            CHECK(cudaMemcpy(d, in.data(), b, cudaMemcpyHostToDevice) == cudaSuccess);
            if (held < 0) hy4::softmax_plain_kernel<<<kKinds, 256>>>(d, n);
            else hy4::softmax_kernel<<<kKinds, 256, (size_t) held * 4>>>(d, n, held);
            CHECK(cudaGetLastError() == cudaSuccess);
            CHECK(cudaMemcpy(o.data(), d, b, cudaMemcpyDeviceToHost) == cudaSuccess);
            return o;
        };
        CHECK(cudaFuncSetAttribute(hy4::softmax_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   hy4::kSoftmaxHeld * 4) == cudaSuccess);
        const std::vector<float> ref = out(-1);
        for (int k : {0, 1, 2, 3, 4, 5, 7, 10}) {   // (the reference itself: each of these rows sums to 1)
            if (k == 7 && n == 1) continue;         // (its only value is -inf)
            double sum = 0.0;
            for (int i = 0; i < n; ++i) sum += ref[(size_t) k * n + i];
            CHECK(std::fabs(sum - 1.0) < 1e-3);
        }
        for (int held : {std::min(n, hy4::kSoftmaxHeld), std::min(n, 100), 0}) {
            const std::vector<float> o = out(held);
            size_t other = 0;
            for (size_t i = 0; i < o.size(); ++i)
                other += std::memcmp(&o[i], &ref[i], 4) != 0 && !(std::isnan(o[i]) && std::isnan(ref[i]));
            if (other) std::fprintf(stderr, "softmax: n %d, held %d: %zu values differ\n", n, held, other);
            CHECK(other == 0);
        }
        cudaFree(d);
    }
}

}  // namespace

void test_to_bf16_file() {
    auto same = [](int kind, const std::vector<uint8_t>& in, size_t n) {
        std::vector<uint16_t> ref(n), o(n);
        hy4::to_16_host(in.data(), kind, n, (uint8_t*) ref.data(), false);
        uint8_t* d = nullptr;
        uint16_t* q = nullptr;
        CHECK(cudaMalloc(&d, in.size()) == cudaSuccess && cudaMalloc(&q, n * 2) == cudaSuccess);
        CHECK(cudaMemcpy(d, in.data(), in.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        hy4::to_bf16_file_kernel<<<(int) std::min<size_t>((n + 255) / 256, 65535), 256>>>(d, kind, n, q);
        CHECK(cudaGetLastError() == cudaSuccess);
        CHECK(cudaMemcpy(o.data(), q, n * 2, cudaMemcpyDeviceToHost) == cudaSuccess);
        size_t other = 0;
        for (size_t i = 0; i < n; ++i) other += o[i] != ref[i];
        if (other) std::fprintf(stderr, "to_bf16: kind %d: %zu of %zu values differ\n", kind, other, n);
        CHECK(other == 0);
        cudaFree(d);
        cudaFree(q);
    };
    std::vector<uint8_t> f16(65536 * 2), q8;
    for (int i = 0; i < 65536; ++i) ((uint16_t*) f16.data())[i] = (uint16_t) i;
    same(hy4::kF16, f16, 65536);
    for (int h = 0; h < 65536; ++h) {
        for (int b = 0; b < 8; ++b) {           // (8 blocks of 32: all 256 int8)
            q8.push_back((uint8_t) h);
            q8.push_back((uint8_t) (h >> 8));
            for (int j = 0; j < 32; ++j) q8.push_back((uint8_t) (b * 32 + j));
        }
    }
    same(hy4::kQ8, q8, q8.size() / 34 * 32);
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("hy4_vision_test: no GPU, skipped\n");
        return 0;
    }
    test_clamp_and_nan_preservation();
    test_fp16_gemm_parity();
    test_softmax_bits();
    test_to_bf16_file();
    std::printf("hy4_vision_test: %s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
