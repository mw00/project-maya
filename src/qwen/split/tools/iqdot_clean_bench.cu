// HIP micro-benchmark of the three i-quant decode dots (fnx_vec_dot_iq3_s / iq3_xxs / iq2_s_q8_1) from whichever iqdot header is first on the include path
// (the current iqdot_hip.cuh, or the clean one through a shim).  L2-resident working set, each thread sums many dots.  Prints "<type> <median ms>" lines.
//   build: as tools/iqdot_test.cu (see engine/tests/clean_p2 / the p9 scripts), run:  iqdot_clean_bench [reps] [runs]
#include "kernels.hpp"
#include "env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "qdot.cuh"
#include "iqdot_hip.cuh"

namespace {

template <int T> struct Dots;
template <> struct Dots<0> {
    static constexpr int BYTES = sizeof(block_iq3_s);
    __device__ static float f(const void* v, const block_q8_1* y, int k, int i) { return fnx::fnx_vec_dot_iq3_s_q8_1(v, y, k, i); }
};
template <> struct Dots<1> {
    static constexpr int BYTES = sizeof(block_iq3_xxs);
    __device__ static float f(const void* v, const block_q8_1* y, int k, int i) { return fnx::fnx_vec_dot_iq3_xxs_q8_1(v, y, k, i); }
};
template <> struct Dots<2> {
    static constexpr int BYTES = sizeof(block_iq2_s);
    __device__ static float f(const void* v, const block_q8_1* y, int k, int i) { return fnx::fnx_vec_dot_iq2_s_q8_1(v, y, k, i); }
};

template <int T>
__global__ void k_bench(const char* w, const block_q8_1* y, int nblocks, int reps, float* out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int n = nblocks * 8;
    float acc = 0.f;
    int e = (t * 7) % n;
    for (int r = 0; r < reps; ++r) {
        const int kbx = e >> 3, iqs = (e & 7) * 2;
        acc += Dots<T>::f(w, y + (size_t) kbx * 8, kbx, iqs);
        e += 13;
        if (e >= n) e -= n;
    }
    out[t] = acc;
}

template <int T>
void run(const char* name, int reps, int runs) {
    constexpr int B = Dots<T>::BYTES;
    const int nblocks = 4096;
    std::mt19937 rng(7 + T);
    std::vector<unsigned char> w((size_t) nblocks * B);
    for (auto& c : w) c = (unsigned char) rng();
    for (int k = 0; k < nblocks; ++k) {
        const __half h = __float2half((float) ((int) (rng() % 2001) - 1000) / 400.0f);
        std::memcpy(&w[(size_t) k * B], &h, 2);
    }
    std::vector<block_q8_1> y((size_t) nblocks * 8);
    for (auto& b : y) {
        for (int i = 0; i < 32; ++i) b.qs[i] = (int8_t) (int) (rng() % 255 - 127);
        b.ds = make_half2(__float2half((float) (rng() % 1000) / 500.0f), __float2half(1.f));
    }
    char* dw;
    block_q8_1* dy;
    float* dout;
    const int threads = 256, blocks = 2048;
    cudaMalloc(&dw, w.size());
    cudaMalloc(&dy, y.size() * sizeof(block_q8_1));
    cudaMalloc(&dout, sizeof(float) * threads * blocks);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dy, y.data(), y.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice);
    k_bench<T><<<blocks, threads>>>(dw, dy, nblocks, reps / 8, dout);
    cudaDeviceSynchronize();
    std::vector<float> ms;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < runs; ++i) {
        cudaEventRecord(a);
        k_bench<T><<<blocks, threads>>>(dw, dy, nblocks, reps, dout);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        float m;
        cudaEventElapsedTime(&m, a, b);
        ms.push_back(m);
    }
    std::sort(ms.begin(), ms.end());
    std::printf("%s %.3f\n", name, ms[ms.size() / 2]);
    cudaFree(dw); cudaFree(dy); cudaFree(dout);
}

}  // namespace

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 4096;
    const int runs = argc > 2 ? std::atoi(argv[2]) : 9;
    run<0>("IQ3_S", reps, runs);
    run<1>("IQ3_XXS", reps, runs);
    run<2>("IQ2_S", reps, runs);
    return 0;
}
