#include "ik2_layer_handoff.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace handoff = ik2::layer_handoff;

static void check(cudaError_t err, const char* expression) {
    if (err == cudaSuccess) return;
    std::fprintf(stderr, "%s: %s\n", expression, cudaGetErrorString(err));
    std::exit(1);
}
#define CU(expression) check((expression), #expression)

__device__ static uint32_t bits(size_t i, unsigned seed) {
    return (uint32_t)i * 0x9e3779b9u ^ (seed * 0x7f4a7c15u);
}

__device__ static float bank_value(size_t i, size_t width, unsigned seed) {
    const float x = ((int) (bits(i, seed) % 4001u) - 2000) * 0.001f;
    if ((i / width) % 2 == 0) return x;
    return i % width == 0 ? 131072.0f : x * 30000.0f;
}

__global__ static void fill(uint32_t* out, size_t words, unsigned seed, size_t packed_width = 0) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) out[i] = packed_width ? __float_as_uint(bank_value(i, packed_width, seed)) : bits(i, seed);
}

__global__ static void verify(const uint32_t* out, size_t words, unsigned seed, unsigned* errors,
                              size_t packed_width = 0) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= words) return;
    uint32_t expected = bits(i, seed);
    if (packed_width) {
        const float scale = (i / packed_width) % 2 == 0 ? 1.0f : 4.0f;
        expected = __float_as_uint(__half2float(__float2half_rn(bank_value(i, packed_width, seed) / scale)) * scale);
    }
    if (out[i] != expected) atomicAdd(errors, 1u);
}

struct Fixture {
    size_t width = 4608;
    size_t rows;
    handoff::State state[2]{};
    handoff::Packing packing;
    cudaStream_t streams[2]{};
    cudaEvent_t ready[handoff::kSpans][ik2::pfx_copy::kPipelinePieces]{};
    void* host = nullptr;
    unsigned* errors = nullptr;

    explicit Fixture(size_t max_rows) : rows(max_rows) {
        for (int d = 0; d < 2; ++d) {
            CU(cudaSetDevice(d));
            CU(cudaStreamCreateWithFlags(&streams[d], cudaStreamNonBlocking));
            state[d].bank_stride = (rows + 1 + d) * width;
            CU(cudaMalloc(&state[d].hidden, (rows * width + 1) * sizeof(float)));
            CU(cudaMalloc(&state[d].banks, handoff::kBanks * state[d].bank_stride * sizeof(float)));
            CU(cudaMalloc(&state[d].positions, (rows + 1) * sizeof(int)));
            CU(cudaMalloc(&packing.buffers[d], ik2::pfx_half::bytes(rows, width)));
        }
        CU(cudaMalloc(&errors, sizeof(unsigned)));
        CU(cudaSetDevice(0));
        CU(cudaHostAlloc(&host, handoff::bytes(rows, width), cudaHostAllocPortable));
        for (auto& span : ready)
            for (auto& event : span) CU(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    }

    ~Fixture() {
        CU(cudaSetDevice(1));
        CU(cudaFree(errors));
        CU(cudaSetDevice(0));
        for (auto& span : ready)
            for (auto& event : span) CU(cudaEventDestroy(event));
        CU(cudaFreeHost(host));
        for (int d = 0; d < 2; ++d) {
            CU(cudaSetDevice(d));
            CU(cudaStreamDestroy(streams[d]));
            CU(cudaFree(packing.buffers[d]));
            CU(cudaFree(state[d].positions));
            CU(cudaFree(state[d].banks));
            CU(cudaFree(state[d].hidden));
        }
    }

    static uint32_t* bank(const handoff::State& s, int b) {
        return reinterpret_cast<uint32_t*>(s.banks + b * s.bank_stride);
    }

    void roundtrip(size_t n, unsigned seed, unsigned mask = 0) {
        packing.banks = mask;
        const unsigned active = n >= handoff::kPackedMinRows ? mask : 0;
        const size_t count = n * width;
        const unsigned grid = (unsigned)((count + 255) / 256);
        CU(cudaSetDevice(1));
        CU(cudaMemsetAsync(errors, 0, sizeof(unsigned), streams[1]));
        CU(cudaMemsetAsync(state[1].hidden + count, 0x71, sizeof(uint32_t), streams[1]));
        CU(cudaMemsetAsync(state[1].positions + n, 0x71, sizeof(uint32_t), streams[1]));
        for (int b = 0; b < handoff::kBanks; ++b)
            CU(cudaMemsetAsync(bank(state[1], b) + count, 0x71, sizeof(uint32_t), streams[1]));

        CU(cudaSetDevice(0));
        fill<<<grid, 256, 0, streams[0]>>>(reinterpret_cast<uint32_t*>(state[0].hidden), count, seed);
        for (int b = 0; b < handoff::kBanks; ++b)
            fill<<<grid, 256, 0, streams[0]>>>(bank(state[0], b), count, seed + 1 + b,
                                              (active & (1u << b)) ? width : 0);
        const unsigned pos_grid = (unsigned)((n + 255) / 256);
        fill<<<pos_grid, 256, 0, streams[0]>>>(reinterpret_cast<uint32_t*>(state[0].positions), n, seed + 5);
        CU(cudaGetLastError());

        CU(handoff::copy(state[0], state[1], n, width, host, ready, streams[0], streams[1], packing));
        verify<<<grid, 256, 0, streams[1]>>>(reinterpret_cast<uint32_t*>(state[1].hidden), count, seed, errors);
        for (int b = 0; b < handoff::kBanks; ++b)
            verify<<<grid, 256, 0, streams[1]>>>(bank(state[1], b), count, seed + 1 + b, errors,
                                                (active & (1u << b)) ? width : 0);
        verify<<<pos_grid, 256, 0, streams[1]>>>(reinterpret_cast<uint32_t*>(state[1].positions), n, seed + 5, errors);
        CU(cudaGetLastError());
        CU(cudaStreamSynchronize(streams[1]));

        unsigned wrong = 0;
        CU(cudaMemcpy(&wrong, errors, sizeof(wrong), cudaMemcpyDeviceToHost));
        if (wrong) {
            std::fprintf(stderr, "%zu rows: %u words changed\n", n, wrong);
            std::exit(1);
        }
        auto require_guard = [](const void* address) {
            uint32_t marker;
            CU(cudaMemcpy(&marker, address, sizeof(marker), cudaMemcpyDeviceToHost));
            if (marker != 0x71717171u) std::exit(2);
        };
        require_guard(state[1].hidden + count);
        require_guard(state[1].positions + n);
        for (int b = 0; b < handoff::kBanks; ++b) require_guard(bank(state[1], b) + count);
        std::printf("%zu rows, mask %u: %zu bytes and all six guards match\n",
                    n, mask, handoff::bytes(n, width, active));
    }
};

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2) return 77;
    Fixture fixture(16384);
    unsigned seed = 41;
    for (const size_t rows : {1u, 17u, 8458u, 16384u, 73u, 1u}) {
        fixture.roundtrip(rows, seed);
        seed += 31;
    }
    for (const unsigned mask : {5u, 15u}) {
        for (const size_t rows : {1u, 127u, 128u, 8458u, 16384u}) {
            fixture.roundtrip(rows, seed, mask);
            seed += 31;
        }
    }
}
