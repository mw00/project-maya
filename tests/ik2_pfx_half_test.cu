#include "ik2_pfx_copy.cuh"
#include "ik2_pfx_half.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace half_wire = ik2::pfx_half;
namespace copy = ik2::pfx_copy;

static void check(cudaError_t err) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(err));
    std::exit(1);
}

__global__ static void add_reference(const float* peer, float* output, size_t count) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) output[i] += peer[i];
}

static void run(int rows, int width, bool extremes) {
    constexpr float local = 0.25f;
    const size_t count = (size_t) rows * width;
    const size_t fast_bytes = half_wire::bytes(rows, width), ref_bytes = count * sizeof(float);
    std::vector<float> input(count);
    for (size_t i = 0; i < count; ++i)
        input[i] = ((int) (i * 113 % 8191) - 4095) / 525.0f;
    if (extremes) {
        input[0] = 65504.0f;
        input[width] = std::numeric_limits<float>::max();
        input[width + 1] = -input[width];
        input[2 * width] = std::numeric_limits<float>::infinity();
        input[2 * width + 1] = std::numeric_limits<float>::quiet_NaN();
        input[3 * width] = 0x1p-25f;
    }

    cudaEvent_t ready[copy::kPipelinePieces];
    cudaStream_t send, receive;
    float *source = nullptr, *output = nullptr, *host = nullptr;
    void *wire = nullptr, *dest = nullptr;
    check(cudaSetDevice(1));
    check(cudaStreamCreateWithFlags(&send, cudaStreamNonBlocking));
    for (auto& event : ready) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    check(cudaMalloc(&source, ref_bytes));
    check(cudaMalloc(&wire, fast_bytes));
    check(cudaMemcpy(source, input.data(), ref_bytes, cudaMemcpyHostToDevice));
    check(cudaSetDevice(0));
    check(cudaStreamCreateWithFlags(&receive, cudaStreamNonBlocking));
    check(cudaMalloc(&output, ref_bytes));
    check(cudaMalloc(&dest, ref_bytes));
    check(cudaMallocHost(&host, ref_bytes));

    std::vector<float> result(count, local);
    auto roundtrip = [&](bool pack) {
        check(cudaSetDevice(0));
        check(cudaMemcpyAsync(output, result.data(), ref_bytes, cudaMemcpyHostToDevice, receive));
        check(cudaStreamSynchronize(receive));
        const auto start = std::chrono::steady_clock::now();
        const size_t bytes = pack ? fast_bytes : ref_bytes;
        check(cudaSetDevice(1));
        if (pack) {
            half_wire::pack<<<rows, half_wire::kBlock, 0, send>>>(source, wire, rows, width);
            check(cudaGetLastError());
        }
        const int pieces = copy::pieces(bytes, true);
        check(copy::download(host, pack ? wire : source, bytes, pieces, ready, send));
        check(cudaSetDevice(0));
        check(copy::upload(dest, host, bytes, pieces, ready, receive));
        if (pack)
            half_wire::add<<<rows, half_wire::kBlock, 0, receive>>>(dest, output, rows, width);
        else
            add_reference<<<(count + 255) / 256, 256, 0, receive>>>(static_cast<const float*>(dest), output, count);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(receive));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };

    roundtrip(false);
    roundtrip(true);
    double ref[5], packed[5];
    for (int i = 0; i < 5; ++i) {
        ref[i] = roundtrip(false);
        packed[i] = roundtrip(true);
    }
    check(cudaMemcpy(result.data(), output, ref_bytes, cudaMemcpyDeviceToHost));
    for (int row = 0; row < rows; ++row) {
        const size_t offset = (size_t) row * width;
        float peak = 0.0f;
        for (int i = 0; i < width; ++i)
            if (std::isfinite(input[offset + i])) peak = std::max(peak, std::fabs(input[offset + i]));
        const float scale = peak <= 65504.0f ? 1.0f : peak * 0x1p-15f;
        for (int i = 0; i < width; ++i) {
            const float value = input[offset + i];
            const float expected = local + __half2float(__float2half_rn(value * (1.0f / scale))) * scale;
            const float actual = result[offset + i];
            if (actual != expected && !(std::isnan(actual) && std::isnan(expected))) {
                std::fprintf(stderr, "Mismatch at row %d, column %d: expected %g, got %g\n", row, i, expected, actual);
                std::exit(1);
            }
        }
    }
    std::sort(ref, ref + 5);
    std::sort(packed, packed + 5);
    std::printf("%d x %d: %zu -> %zu bytes; copy and add %.3f -> %.3f ms with pack and fused add\n",
                rows, width, ref_bytes, fast_bytes, ref[2], packed[2]);
    check(cudaFree(dest));
    check(cudaFree(output));
    check(cudaFreeHost(host));
    check(cudaStreamDestroy(receive));
    check(cudaSetDevice(1));
    check(cudaFree(wire));
    check(cudaFree(source));
    for (auto event : ready) check(cudaEventDestroy(event));
    check(cudaStreamDestroy(send));
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) {
        std::puts("skip: two CUDA GPUs required");
        return 77;
    }
    run(4, 65, true);
    run(8458, 4608, false);
    run(16384, 4608, false);
}
