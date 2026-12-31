// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
// Standalone CUDA/HIP check. Links q4_gpu and q4_core.
#include "gpu/q4k_kvarn.h"
#include "q4t_kvarn.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace q4::kvarn;
using namespace q4::kvarn::reference;

namespace {
template<class T> T * alloc_shared(size_t count) {
    void * p = nullptr;
#if defined(Q4_GPU_HIP)
    if (q4g_malloc_host_mapped(&p, count * sizeof(T)) != Q4G(Success)) return nullptr;
#else
    if (cudaMallocManaged(&p, count * sizeof(T)) != cudaSuccess) return nullptr;
#endif
    return static_cast<T *>(p);
}

void free_shared(void * p) {
#if defined(Q4_GPU_HIP)
    (void) q4g_free_host(p);
#else
    (void) cudaFree(p);
#endif
}
}  // namespace

constexpr int pitch = 512;
__global__ void Q4_LAUNCH_BOUNDS(seal_threads) run(const uint16_t * input, uint8_t * tile, int bits, int passes) {
    Q4_DYNAMIC_SMEM(unsigned char, lds);
    seal(q4_item{}, lds, input + 128, pitch, tile + 4, bits, passes);
}

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    int count = 0;
    const auto status = Q4G(GetDeviceCount)(&count);
    if (status == Q4G(ErrorNoDevice) || status == Q4G(ErrorInsufficientDriver) || (status == Q4G(Success) && !count)) {
        std::fprintf(stderr, "GPU device unavailable\n");
        return 77;
    }
    CHECK(status == Q4G(Success));
    uint16_t * input = alloc_shared<uint16_t>(width * pitch);
    uint8_t * result = alloc_shared<uint8_t>(tile_bytes(8) + 8);
    CHECK(input != nullptr && result != nullptr);
    matrix x, ref, decoded;
    uint32_t seed = 1337;
    for (int pattern = 0; pattern < 6; ++pattern) {
        double energy = 0;
        for (int i = 0; i < elements; ++i) {
            seed = 1664525u * seed + 1013904223u;
            const float v = ((seed >> 8) / 8388608.f - 1.f) * (1 + i % 7);
            uint16_t h = 0;
            if (pattern == 4) {
                const float a = ((i / width + i % width) & 1) ? 65504.f : -65504.f;
                h = q4::fp32_to_fp16(a);
            } else if (pattern == 5) {
                const int col = i % width;
                h = col == 0 ? q4::fp32_to_fp16(65504.f)
                    : col == 1 ? q4::fp32_to_fp16(-65504.f)
                    : uint16_t(0x0001u);  // smallest positive FP16 subnormal
            } else {
                const float a = pattern == 0 ? v : pattern == 1 ? 0.f : pattern == 2 ? 65504.f :
                                v * (i / width % 9 == 0 ? 31.f : 0.125f);
                h = q4::fp32_to_fp16(a);
            }
            input[i / width * pitch + i % width + 128] = h;
            x[i] = q4::fp16_to_fp32(h);
            energy += double(x[i]) * x[i];
        }
        for (int passes : {8, 16}) {
            for (int bits = 2; bits <= 8; ++bits) {
                const int size = tile_bytes(bits);
                std::memset(result, 0xa5, size + 8);
                Q4_LAUNCH(run, 1, seal_threads, seal_lds_bytes, 0, input, result, bits, passes);
                CHECK(Q4G(GetLastError)() == Q4G(Success));
                CHECK(Q4G(DeviceSynchronize)() == Q4G(Success));
                for (int j = 0; j < 4; ++j) CHECK(result[j] == 0xa5 && result[size + 4 + j] == 0xa5);
                std::vector<uint8_t> gold(size);
                CHECK(encode(x, bits, passes, gold.data(), size));
                CHECK(decode(gold.data(), size, bits, ref));
                CHECK(decode(result + 4, size, bits, decoded));
                double err = 0, baseline = 0, diff = 0;
                for (int i = 0; i < elements; ++i) {
                    CHECK(std::isfinite(decoded[i]));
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

    // Non-finite inputs (NaN / +inf / -inf) must clamp codes cleanly inside [0, levels] without wraparound.
    for (int edge = 0; edge < 2; ++edge) {
        for (int r = 0; r < width; ++r) {
            for (int c = 0; c < width; ++c) {
                uint16_t h = uint16_t(0x7e00u);  // FP16 qNaN
                if (edge == 1) {
                    if (r < 64) {
                        h = q4::fp32_to_fp16(((r + c) & 1) ? 65504.f : -65504.f);
                    } else if (r < 80) {
                        h = uint16_t(0x7c00u);  // +inf (exercises step > 0 with NaN ratio)
                    } else if (r < 96) {
                        h = uint16_t(0xfc00u);  // -inf
                    }
                }
                input[r * pitch + c + 128] = h;
            }
        }
        for (int bits = 2; bits <= 8; ++bits) {
            const int size = tile_bytes(bits);
            const int levels = (1 << bits) - 1;
            std::memset(result, 0xa5, size + 8);
            Q4_LAUNCH(run, 1, seal_threads, seal_lds_bytes, 0, input, result, bits, 8);
            CHECK(Q4G(GetLastError)() == Q4G(Success));
            CHECK(Q4G(DeviceSynchronize)() == Q4G(Success));
            for (int j = 0; j < 4; ++j) CHECK(result[j] == 0xa5 && result[size + 4 + j] == 0xa5);
            for (int r = 0; r < width; ++r) {
                for (int c = 0; c < width; ++c) {
                    const int code = read_code(result + 4, bits, r, c);
                    CHECK(code >= 0 && code <= levels);
                    if (edge == 0 || r >= 64) CHECK(code == 0);
                }
            }
        }
    }

    free_shared(result);
    free_shared(input);
    std::puts("KVarN GPU checks passed");
}
