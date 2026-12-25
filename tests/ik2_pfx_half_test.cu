#include "ik2_pfx_copy.cuh"
#include "ik2_pfx_half.cuh"
#include "ik2_pfx_q8.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace half_wire = ik2::pfx_half;
namespace q8_wire = ik2::pfx_q8;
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

enum class Wire { fp32, fp16, q8 };

static float reference_q8(float value, float peak) {
    if (!std::isfinite(value)) return value;
    if (peak == 0.0f) return 0.0f;
    const float code = std::nearbyint((value / peak) * 126.0f);
    return (code * (1.0f / 126.0f)) * peak;
}

static void run(int rows, int width, bool extremes) {
    constexpr float local = 0.25f;
    const size_t count = (size_t) rows * width;
    const size_t fast_bytes = half_wire::bytes(rows, width), ref_bytes = count * sizeof(float);
    const size_t q8_bytes = q8_wire::bytes(count);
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
        std::fill(input.end() - 4, input.end(), 0.0f);
        input[count - 2] = std::numeric_limits<float>::denorm_min();
        input[count - 1] = -input[count - 2];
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
    auto roundtrip = [&](Wire mode) {
        check(cudaSetDevice(0));
        check(cudaMemcpyAsync(output, result.data(), ref_bytes, cudaMemcpyHostToDevice, receive));
        check(cudaStreamSynchronize(receive));
        const auto start = std::chrono::steady_clock::now();
        size_t bytes = ref_bytes;
        check(cudaSetDevice(1));
        switch (mode) {
            case Wire::fp32: break;
            case Wire::fp16:
                bytes = fast_bytes;
                half_wire::pack<<<rows, half_wire::kBlock, 0, send>>>(source, wire, rows, width);
                break;
            case Wire::q8:
                bytes = q8_bytes;
                q8_wire::pack<<<q8_wire::grid(count), q8_wire::kBlock, 0, send>>>(source, wire, count);
                break;
        }
        check(cudaGetLastError());
        const int pieces = copy::pieces(bytes, true);
        check(copy::download(host, mode == Wire::fp32 ? source : wire, bytes, pieces, ready, send));
        check(cudaSetDevice(0));
        check(copy::upload(dest, host, bytes, pieces, ready, receive));
        switch (mode) {
            case Wire::fp32:
                add_reference<<<(count + 255) / 256, 256, 0, receive>>>(static_cast<const float*>(dest), output, count);
                break;
            case Wire::fp16:
                half_wire::add<<<rows, half_wire::kBlock, 0, receive>>>(dest, output, rows, width);
                break;
            case Wire::q8:
                q8_wire::add<<<q8_wire::grid(count), q8_wire::kBlock, 0, receive>>>(dest, output, count);
                break;
        }
        check(cudaGetLastError());
        check(cudaStreamSynchronize(receive));
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    };

    roundtrip(Wire::fp32);
    roundtrip(Wire::fp16);
    roundtrip(Wire::q8);
    double ref[5], packed[5], q8[5];
    for (int i = 0; i < 5; ++i) {
        ref[i] = roundtrip(Wire::fp32);
        q8[i] = roundtrip(Wire::q8);
        packed[i] = roundtrip(Wire::fp16);
    }
    std::vector<float> actuals(count);
    check(cudaMemcpy(actuals.data(), output, ref_bytes, cudaMemcpyDeviceToHost));
    for (int row = 0; row < rows; ++row) {
        const size_t offset = (size_t) row * width;
        float peak = 0.0f;
        for (int i = 0; i < width; ++i)
            if (std::isfinite(input[offset + i])) peak = std::max(peak, std::fabs(input[offset + i]));
        const float scale = peak <= 65504.0f ? 1.0f : peak * 0x1p-15f;
        for (int i = 0; i < width; ++i) {
            const float value = input[offset + i];
            const float expected = local + __half2float(__float2half_rn(value * (1.0f / scale))) * scale;
            const float actual = actuals[offset + i];
            if (actual != expected && !(std::isnan(actual) && std::isnan(expected))) {
                std::fprintf(stderr, "Mismatch at row %d, column %d: expected %g, got %g\n", row, i, expected, actual);
                std::exit(1);
            }
        }
    }
    if (extremes) result[count - 1] = result[count - 2] = 0.0f;
    roundtrip(Wire::q8);
    check(cudaMemcpy(actuals.data(), output, ref_bytes, cudaMemcpyDeviceToHost));
    double squared_error = 0.0, squared_signal = 0.0;
    for (size_t offset = 0; offset < count; offset += 64) {
        const size_t end = std::min(count, offset + 64);
        float peak = 0.0f;
        for (size_t i = offset; i < end; ++i)
            if (std::isfinite(input[i])) peak = std::max(peak, std::fabs(input[i]));
        for (size_t i = offset; i < end; ++i) {
            const float expected = result[i] + reference_q8(input[i], peak);
            const float actual = actuals[i];
            if (actual != expected && !(std::isnan(actual) && std::isnan(expected))) {
                std::fprintf(stderr, "Q8 mismatch at element %zu: expected %g, got %g\n", i, expected, actual);
                std::exit(1);
            }
            if (std::isfinite(input[i])) {
                const double error = (double) actual - (double) input[i] - result[i];
                squared_error += error * error;
                squared_signal += (double) input[i] * input[i];
            }
        }
    }
    std::sort(ref, ref + 5);
    std::sort(packed, packed + 5);
    std::sort(q8, q8 + 5);
    std::printf("%d x %d: FP32 %zu bytes %.3f ms, FP16 %zu bytes %.3f ms, INT8 %zu bytes %.3f ms; INT8 RMS error %.4f%%\n",
                rows, width, ref_bytes, ref[2], fast_bytes, packed[2], q8_bytes, q8[2],
                100.0 * std::sqrt(squared_error / squared_signal));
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
