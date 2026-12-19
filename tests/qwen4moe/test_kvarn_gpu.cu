// Project Maya - qwen4moe
// SPDX-License-Identifier: LicenseRef-Maya-Attribution-1.0
// Standalone CUDA check. Compile with nvcc -std=c++17 --fmad=false, linking q4_core.
#include "gpu/q4k_kvarn.h"
#include "q4t_kvarn.h"

#include <cstdio>
#include <vector>

using namespace q4::kvarn;
using namespace q4::kvarn::reference;

constexpr int pitch = 512;
__global__ void Q4_LAUNCH_BOUNDS(seal_threads) run(const uint16_t * input, uint8_t * tile, int bits, int passes) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    seal(q4_item{}, lds, input + 128, pitch, tile + 4, bits, passes);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !count)) {
        std::fprintf(stderr, "CUDA device unavailable\n");
        return 77;
    }
    CHECK(status == cudaSuccess);
    uint16_t * input;
    uint8_t * result;
    CHECK(cudaMallocManaged(&input, width * pitch * sizeof(uint16_t)) == cudaSuccess);
    CHECK(cudaMallocManaged(&result, tile_bytes(8) + 8) == cudaSuccess);
    matrix x, ref, decoded;
    uint32_t seed = 1337;
    for (int pattern = 0; pattern < 4; ++pattern) {
        double energy = 0;
        for (int i = 0; i < elements; ++i) {
            seed = 1664525u * seed + 1013904223u;
            const float v = ((seed >> 8) / 8388608.f - 1.f) * (1 + i % 7);
            const float a = pattern == 0 ? v : pattern == 1 ? 0.f : pattern == 2 ? 65504.f :
                            v * (i / width % 9 == 0 ? 31.f : 0.125f);
            const uint16_t h = q4::fp32_to_fp16(a);
            input[i / width * pitch + i % width + 128] = h;
            x[i] = q4::fp16_to_fp32(h);
            energy += double(x[i]) * x[i];
        }
        for (int passes : {8, 16}) {
            for (int bits = 2; bits <= 8; ++bits) {
                const int size = tile_bytes(bits);
                std::memset(result, 0xa5, size + 8);
                Q4_LAUNCH(run, 1, seal_threads, seal_lds_bytes, 0, input, result, bits, passes);
                CHECK(cudaGetLastError() == cudaSuccess);
                CHECK(cudaDeviceSynchronize() == cudaSuccess);
                for (int j = 0; j < 4; ++j) CHECK(result[j] == 0xa5 && result[size + 4 + j] == 0xa5);
                std::vector<uint8_t> gold(size);
                CHECK(encode(x, bits, passes, gold.data(), size));
                CHECK(decode(gold.data(), size, bits, ref));
                CHECK(decode(result + 4, size, bits, decoded));
                double err = 0, baseline = 0, diff = 0;
                for (int i = 0; i < elements; ++i) {
                    const double e = decoded[i] - x[i], f = ref[i] - x[i], d = decoded[i] - ref[i];
                    err += e * e;
                    baseline += f * f;
                    diff += d * d;
                }
                const double norm = std::max(1., energy);
                std::printf("pattern=%d passes=%d bits=%d GPU=%.8g ref=%.8g delta=%.8g\n",
                            pattern, passes, bits, err / norm, baseline / norm, diff / norm);
                CHECK(diff <= 0.01 * baseline + 1.e-10 * norm);
                CHECK(err <= 1.01 * baseline + 1.e-10 * norm);
            }
        }
    }
    CHECK(cudaFree(result) == cudaSuccess);
    CHECK(cudaFree(input) == cudaSuccess);
    std::puts("KVarN GPU checks passed");
}
