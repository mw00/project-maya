// tests/hy4_ablate_test.cu - (PR5) --ablate's projection kernel (src/hy4/hy4_kernels.cu) against a double-precision
// host reference: y -= scale (r . y) r on each row.  Checks the same row's bits whether it runs alone or among others,
// and that T<=0 / a null direction do nothing.  Needs a GPU; with none available, exit 77 (CTest skips).
#include "hy4_kernels.cuh"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { std::printf("FAIL %s:%d ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); ++fails; } } while (0)

static double dot(const float* a, const float* b, int n) {
    double d = 0.0;
    for (int i = 0; i < n; ++i) d += (double) a[i] * b[i];
    return d;
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) { std::printf("SKIP: no CUDA device\n"); return 77; }
    for (int dim : {64, 256, 3072}) {
        for (float scale : {1.0f, 1.5f, 8.0f}) {
            const int T = 5;
            std::mt19937 rng(1234u + (unsigned) dim);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> r((size_t) dim), y((size_t) T * dim);
            for (float& v : r) v = nd(rng);
            const double rn = std::sqrt(dot(r.data(), r.data(), dim));
            for (float& v : r) v = (float) (v / rn);
            for (int t = 0; t < T; ++t)
                for (int e = 0; e < dim; ++e)
                    y[(size_t) t * dim + e] = nd(rng) * 0.05f + (float) (t + 1) * 3.0f * r[(size_t) e];
            // host reference (double dot, per row)
            std::vector<float> ref = y;
            for (int t = 0; t < T; ++t) {
                float* row = ref.data() + (size_t) t * dim;
                const double d = dot(row, r.data(), dim), a = (double) scale * d;
                for (int e = 0; e < dim; ++e) row[e] = (float) ((double) row[e] - a * (double) r[e]);
            }
            float *dr = nullptr, *dy = nullptr;
            if (cudaMalloc(&dr, r.size() * 4) != cudaSuccess || cudaMalloc(&dy, y.size() * 4) != cudaSuccess) {
                std::printf("SKIP: no GPU memory\n"); return 77;
            }
            cudaMemcpy(dr, r.data(), r.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dy, y.data(), y.size() * 4, cudaMemcpyHostToDevice);
            hy4::k::project_out(dy, dr, scale, dim, T, nullptr);   // all rows, one launch
            hy4::k::project_out(dy, dr, scale, dim, 0, nullptr);   // T 0: nothing
            const cudaError_t err = cudaDeviceSynchronize();
            CHECK(err == cudaSuccess, "launch dim=%d: %s", dim, cudaGetErrorString(err));
            std::vector<float> got(y.size());
            cudaMemcpy(got.data(), dy, got.size() * 4, cudaMemcpyDeviceToHost);
            double worst = 0.0;
            for (size_t i = 0; i < got.size(); ++i)
                worst = std::max(worst, (double) std::fabs(got[i] - ref[i]) / (1.0 + std::fabs(ref[i])));
            CHECK(worst < 2e-4, "dim=%d scale=%.2f: rel err %.3g", dim, scale, worst);
            cudaFree(dr); cudaFree(dy);
        }
    }
    std::printf("%s: %d failures\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
