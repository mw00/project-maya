// tests/hy4_ablate_test.cu - maya-hy4's refusal-ablation projection kernel (hy4::k::project_out):
//   1. Row projection accuracy against a double-precision host reference at Hy4's hidden width (3072) and another
//      non-power-of-two width (2048), at scales 1.0, 1.75, and 0.35:
//      max |gpu - ref| within float rounding, and r . y_after == (1 - scale) * (r . y_before).
//   2. Row independence: projecting a single row produces bit-identical bytes to projecting it inside a multi-row batch.
//   3. Early-out safety: T <= 0 (0, -1), dim <= 0, and null pointers leave device memory untouched and report no error.
// Needs a GPU (a few MB); none (or no memory): exit 77, ctest's skip.
#include "hy4_kernels.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(c, ...)                                                                                                  \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::printf("FAIL %s:%d ", __FILE__, __LINE__);                                                            \
            std::printf(__VA_ARGS__);                                                                                  \
            std::printf("\n");                                                                                         \
            ++fails;                                                                                                   \
        }                                                                                                              \
    } while (0)

static double dot(const float* a, const float* b, int n) {
    double d = 0.0;
    for (int i = 0; i < n; ++i) d += (double) a[i] * (double) b[i];
    return d;
}

static void project_row_ref(float* y, const float* r, float scale, int dim) {
    const double d = dot(r, y, dim);
    for (int i = 0; i < dim; ++i) y[i] = (float) ((double) y[i] - (double) scale * d * (double) r[i]);
}

static bool gpu_test(int dim, float scale) {
    const int T = 5;
    std::mt19937 rng(4100u + (unsigned) dim);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> r((size_t) dim), y((size_t) T * dim);
    for (float& v : r) v = nd(rng);
    const double n = std::sqrt(dot(r.data(), r.data(), dim));
    for (float& v : r) v = (float) (v / n);
    for (int t = 0; t < T; ++t)
        for (int e = 0; e < dim; ++e)
            y[(size_t) t * dim + e] = nd(rng) * 0.05f + (float) (t + 1) * 2.5f * r[(size_t) e];

    float *dr = nullptr, *dy = nullptr, *ds = nullptr;
    if (cudaMalloc(&dr, r.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&dy, y.size() * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ds, (size_t) dim * sizeof(float)) != cudaSuccess) {
        std::printf("SKIP: no GPU memory (%s)\n", cudaGetErrorString(cudaGetLastError()));
        if (dr) cudaFree(dr);
        if (dy) cudaFree(dy);
        if (ds) cudaFree(ds);
        return false;
    }
    cudaMemcpy(dr, r.data(), r.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y.data(), y.size() * sizeof(float), cudaMemcpyHostToDevice);

    // Early-out checks before real launch: must not touch dy or trigger kernel error
    hy4::k::project_out(dy, dr, scale, dim, 0, nullptr);
    hy4::k::project_out(dy, dr, scale, dim, -3, nullptr);
    hy4::k::project_out(dy, dr, scale, 0, T, nullptr);
    hy4::k::project_out(nullptr, dr, scale, dim, T, nullptr);
    hy4::k::project_out(dy, nullptr, scale, dim, T, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "early-out sync failed");
    CHECK(hy4::k::errors() == 0, "early-out reported kernel errors");
    std::vector<float> unchanged(y.size());
    cudaMemcpy(unchanged.data(), dy, unchanged.size() * sizeof(float), cudaMemcpyDeviceToHost);
    CHECK(std::memcmp(unchanged.data(), y.data(), y.size() * sizeof(float)) == 0,
          "dim %d scale %g: early-out modified device memory", dim, scale);

    // Batch launch over T rows
    hy4::k::project_out(dy, dr, scale, dim, T, nullptr);
    // Single-row launch for row 2 to verify bit-identical row independence
    cudaMemcpy(ds, y.data() + (size_t) 2 * dim, (size_t) dim * sizeof(float), cudaMemcpyHostToDevice);
    hy4::k::project_out(ds, dr, scale, dim, 1, nullptr);
    const cudaError_t e = cudaDeviceSynchronize();
    CHECK(e == cudaSuccess, "launch: %s", cudaGetErrorString(e));
    CHECK(hy4::k::errors() == 0, "project_out reported kernel errors");

    std::vector<float> got(y.size()), single(dim);
    cudaMemcpy(got.data(), dy, got.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(single.data(), ds, single.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int t = 0; t < T; ++t) {
        std::vector<float> ref(y.begin() + (ptrdiff_t) t * dim, y.begin() + (ptrdiff_t) (t + 1) * dim);
        const double before = dot(r.data(), ref.data(), dim);
        project_row_ref(ref.data(), r.data(), scale, dim);
        const float* g = got.data() + (size_t) t * dim;
        double worst = 0.0;
        const double ynorm = std::sqrt(dot(ref.data(), ref.data(), dim));
        for (int i = 0; i < dim; ++i) worst = std::max(worst, (double) std::fabs(g[i] - ref[(size_t) i]));
        CHECK(worst <= 1e-5 * std::max(1.0, std::fabs(before)), "dim %d scale %g row %d: max |gpu - ref| %.3g",
              dim, scale, t, worst);
        const double after = dot(r.data(), g, dim);
        CHECK(std::fabs(after - (1.0 - scale) * before) <= 1e-5 * std::fabs(before) + 1e-6 * ynorm,
              "dim %d scale %g row %d: r.y after %.6g, want %.6g", dim, scale, t, after, (1.0 - scale) * before);
    }
    CHECK(std::memcmp(single.data(), got.data() + (size_t) 2 * dim, (size_t) dim * sizeof(float)) == 0,
          "dim %d scale %g: single-row launch differs from batched row 2", dim, scale);

    cudaFree(dr);
    cudaFree(dy);
    cudaFree(ds);
    return true;
}

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
        std::printf("SKIP: no GPU device\n");
        return 77;
    }
    for (int dim : {3072, 2048})
        for (float s : {1.0f, 1.75f, 0.35f})
            if (!gpu_test(dim, s)) return fails ? 1 : 77;
    std::printf("hy4_ablate_test: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
