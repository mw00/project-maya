#include "ik2_pfx_copy.cuh"
#include "ik2_pfx_cost.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cost = ik2::pfx_cost;
namespace copy = ik2::pfx_copy;

constexpr int kTokens = 4096;
constexpr int kWidth = 128;
constexpr int kPicks = 3;
constexpr int kExperts = 4;
constexpr std::size_t kRowBytes = kWidth * sizeof(float);

static void check(cudaError_t status) {
    if (status == cudaSuccess) return;
    std::fprintf(stderr, "prefill fixture CUDA error %s\n", cudaGetErrorString(status));
    std::exit(EXIT_FAILURE);
}

template <typename T>
static T* device_alloc(std::size_t count) {
    T* ptr = nullptr;
    check(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

template <typename T>
static T* upload(const std::vector<T>& values, cudaStream_t stream) {
    T* ptr = device_alloc<T>(values.size());
    check(cudaMemcpyAsync(ptr, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
    return ptr;
}

// Integer-valued synthetic outputs make both accumulation orders exactly comparable.
__host__ __device__ static float expert_value(int expert, int token, int col) {
    return float((expert + 1) * 31 + token % 127 - col);
}

__global__ static void make_rows(const int* picks, const int* peer_pick, float* payload, int rows) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= rows * kWidth) return;
    const int pick = peer_pick[i / kWidth];
    payload[i] = expert_value(picks[pick], pick / kPicks, i % kWidth);
}

__global__ static void make_subtotal(const int* picks, const int* peer_row, float* payload) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= kTokens * kWidth) return;
    const int token = i / kWidth;
    float sum = 0;
    for (int j = token * kPicks; j < (token + 1) * kPicks; ++j)
        if (peer_row[j] >= 0) sum += expert_value(picks[j], token, i % kWidth);
    payload[i] = sum;
}

__global__ static void combine(const int* picks, const int* peer_row, const float* payload, float* output, bool subtotal) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= kTokens * kWidth) return;
    const int token = i / kWidth, col = i % kWidth;
    float sum = subtotal ? payload[i] : 0;
    for (int j = token * kPicks; j < (token + 1) * kPicks; ++j) {
        if (peer_row[j] < 0) sum += expert_value(picks[j], token, col);
        else if (!subtotal) sum += payload[peer_row[j] * kWidth + col];
    }
    output[i] = sum;
}

static void run(bool price_subtotals) {
    std::array<int, kExperts> counts{};
    std::vector<int> picks;
    for (int t = 0; t < kTokens; ++t) {
        // GPU 1 owns expert 0 and 1. Expert 2 in RAM can exchange the two return modes.
        for (const int expert : {0, t == 0 ? 2 : 1, 3}) {
            ++counts[expert];
            picks.push_back(expert);
        }
    }
    const std::array<int, kExperts> local{-1, -1, -1, 0};
    const std::array<std::uint8_t, kExperts> held{1, 1, 0, 0};
    const cost::ReturnTraffic traffic{kTokens, kRowBytes, kTokens * kRowBytes, true};
    const std::array<double, 2> links{1e9, 1e9};
    std::vector<std::int8_t> owners;
    const std::size_t peer_rows = cost::assign(counts.size(), counts.data(), local.data(), held.data(), links,
                                              kTokens * kWidth * sizeof(std::uint16_t), kRowBytes / 2, 1e-8, 1e-10,
                                              traffic, price_subtotals, owners);
    assert(owners[0] == 1 && owners[1] == 1 && owners[3] == 0 && owners[2] == int(price_subtotals));

    std::vector<int> peer_pick, peer_row(picks.size(), -1);
    for (int expert = 0; expert < kExperts; ++expert) {
        if (owners[expert] != 1) continue;
        for (int p = 0; p < int(picks.size()); ++p) {
            if (picks[p] != expert) continue;
            peer_row[p] = int(peer_pick.size());
            peer_pick.push_back(p);
        }
    }
    const bool subtotal = traffic.subtotal(peer_pick.size());
    const std::size_t wire_rows = subtotal ? kTokens : peer_pick.size();
    const std::size_t bytes = wire_rows * kRowBytes;
    assert(peer_rows == peer_pick.size() && subtotal == price_subtotals);
    assert(peer_rows == std::size_t(2 * kTokens - (subtotal ? 0 : 1)));
    assert(bytes == traffic.bytes(peer_rows));

    check(cudaSetDevice(1));
    cudaStream_t producer;
    check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    const int pieces = copy::pieces(bytes, true);
    std::array<cudaEvent_t, copy::kPipelinePieces> ready{};
    for (int i = 0; i < pieces; ++i) check(cudaEventCreateWithFlags(&ready[i], cudaEventDisableTiming));
    void* host = nullptr;
    check(cudaHostAlloc(&host, bytes, cudaHostAllocPortable));
    auto* remote_picks = upload(picks, producer);
    auto* remote_peer_rows = upload(peer_row, producer);
    auto* remote_peer_picks = upload(peer_pick, producer);
    auto* payload = device_alloc<float>(wire_rows * kWidth);
    constexpr int threads = 256;
    const int payload_blocks = int((wire_rows * kWidth + threads - 1) / threads);
    if (subtotal) make_subtotal<<<payload_blocks, threads, 0, producer>>>(remote_picks, remote_peer_rows, payload);
    else make_rows<<<payload_blocks, threads, 0, producer>>>(remote_picks, remote_peer_picks, payload, int(wire_rows));
    check(cudaGetLastError());
    check(copy::download(host, payload, bytes, pieces, ready.data(), producer));

    check(cudaSetDevice(0));
    cudaStream_t consumer;
    check(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    auto* local_picks = upload(picks, consumer);
    auto* local_peer_rows = upload(peer_row, consumer);
    auto* received = device_alloc<float>(wire_rows * kWidth);
    auto* output = device_alloc<float>(kTokens * kWidth);
    check(copy::upload(received, host, bytes, pieces, ready.data(), consumer));
    const int output_blocks = (kTokens * kWidth + threads - 1) / threads;
    combine<<<output_blocks, threads, 0, consumer>>>(local_picks, local_peer_rows, received, output, subtotal);
    check(cudaGetLastError());
    std::vector<float> actual(kTokens * kWidth);
    check(cudaMemcpyAsync(actual.data(), output, actual.size() * sizeof(float), cudaMemcpyDeviceToHost, consumer));
    check(cudaStreamSynchronize(consumer));
    for (int t = 0; t < kTokens; ++t) {
        for (int c = 0; c < kWidth; ++c) {
            float expected = 0;
            for (int j = 0; j < kPicks; ++j) expected += expert_value(picks[t * kPicks + j], t, c);
            assert(actual[t * kWidth + c] == expected);
        }
    }
    check(cudaFree(local_picks));
    check(cudaFree(local_peer_rows));
    check(cudaFree(received));
    check(cudaFree(output));
    check(cudaStreamDestroy(consumer));
    check(cudaSetDevice(1));
    check(cudaFree(remote_picks));
    check(cudaFree(remote_peer_rows));
    check(cudaFree(remote_peer_picks));
    check(cudaFree(payload));
    check(cudaFreeHost(host));
    for (int i = 0; i < pieces; ++i) check(cudaEventDestroy(ready[i]));
    check(cudaStreamDestroy(producer));
    std::printf("%s mode, %zu peer picks, %zu transferred bytes, all %zu outputs match\n",
                subtotal ? "subtotal" : "ordered rows", peer_rows, bytes, actual.size());
}

int main() {
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    if (devices < 2) {
        std::fprintf(stderr, "prefill planner fixture requires two CUDA devices\n");
        return EXIT_FAILURE;
    }
    run(false);
    run(true);
}
