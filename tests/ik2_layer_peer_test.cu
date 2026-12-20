#include "ik2_layer_handoff.cuh"
#include "mm3_link.cuh"

#include <cstring>
#include <vector>

namespace handoff = ik2::layer_handoff;

static void check(cudaError_t error) {
    if (error == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(error));
    std::exit(1);
}

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 2 ||
        gpulink::iommu_translates(0) || gpulink::iommu_translates(1)) {
        std::puts("skip: two CUDA GPUs without translated DMA required");
        return 77;
    }

    constexpr int width = 256;
    constexpr int first_rows = 128;
    constexpr int tail_rows = 65;
    constexpr int rows = first_rows + tail_rows;
    constexpr size_t elements = rows * width;
    const size_t total = handoff::bytes(rows, width);
    void* buffer[2]{};
    cudaStream_t stream[2]{};
    handoff::Packing packing;
    for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d));
        check(cudaMalloc(&buffer[d], total));
        check(cudaMalloc(&packing.buffers[d], ik2::pfx_half::bytes(rows, width)));
        check(cudaStreamCreateWithFlags(&stream[d], cudaStreamNonBlocking));
    }
    gpulink::Links probe;
    std::string error;
    if (!probe.setup({0, 1}, {0, 1, 1, 0}, {buffer[0], buffer[1]}, total,
                     {stream[0], stream[1]}, false, false, 1, 1, "IK2_HOST_STAGE", error, /*measure_transport=*/false)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    if (!probe.all_peer) {
        std::printf("skip: no verified peer path (%s)\n", probe.say.c_str());
        return 77;
    }

    check(cudaSetDevice(1));
    cudaEvent_t received;
    check(cudaEventCreateWithFlags(&received, cudaEventDisableTiming));
    check(cudaSetDevice(0));
    cudaEvent_t ready[handoff::kSpans][ik2::pfx_copy::kPipelinePieces]{};
    for (auto& span : ready)
        for (auto& event : span) check(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    uint8_t* host = nullptr;
    check(cudaHostAlloc(&host, total, cudaHostAllocPortable));

    auto state = [&](int device, int row) {
        auto* base = static_cast<float*>(buffer[device]);
        return handoff::State{base + row * width, base + elements + row * width,
            reinterpret_cast<int*>(base + (1 + handoff::kBanks) * elements) + row, elements};
    };
    std::vector<float> input((1 + handoff::kBanks) * elements);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = (int(i % 4093) - 2046) * 113.125f;
    std::vector<int> positions(rows);
    for (int i = 0; i < rows; ++i) positions[i] = 130000 + i;

    auto fill = [&] {
        check(cudaSetDevice(0));
        check(cudaMemcpy(buffer[0], input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        check(cudaMemcpy(state(0, 0).positions, positions.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    };
    auto receive = [&](std::vector<uint8_t>& bytes) {
        check(cudaSetDevice(1));
        check(cudaStreamSynchronize(stream[1]));
        check(cudaMemcpy(bytes.data(), buffer[1], total, cudaMemcpyDeviceToHost));
    };
    for (unsigned mask : {0u, 5u, 15u}) {
        packing.banks = mask;
        std::vector<uint8_t> staged(total), direct(total);
        fill();
        check(handoff::copy(state(0, 0), state(1, 0), first_rows, width, host,
                            ready, stream[0], stream[1], packing));
        check(handoff::copy(state(0, first_rows), state(1, first_rows), tail_rows, width,
                            host + handoff::bytes(first_rows, width, mask), ready,
                            stream[0], stream[1], packing));
        receive(staged);

        fill();
        check(handoff::copy_peer(state(0, 0), state(1, 0), first_rows, width, ready[0][0],
                                 received, stream[0], stream[1], packing));
        check(handoff::copy_peer(state(0, first_rows), state(1, first_rows), tail_rows, width,
                                 ready[0][0], received, stream[0], stream[1], packing));
        check(cudaSetDevice(0));
        check(cudaMemsetAsync(buffer[0], 0, total, stream[0]));
        receive(direct);
        check(cudaSetDevice(0));
        check(cudaStreamSynchronize(stream[0]));
        if (direct != staged) {
            std::fprintf(stderr, "Peer boundary differs from pinned staging for FP16 bank mask %u\n", mask);
            return 1;
        }
    }
    constexpr int decode_width = 4608;
    constexpr int decode_rows = 3;
    const size_t decode_bytes = handoff::bytes(decode_rows, decode_width);
    const size_t wire_bytes = handoff::bytes(1, decode_width);
    uint8_t *decode[2]{}, *wire[2]{};
    for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d));
        check(cudaMalloc(&decode[d], decode_bytes));
        check(cudaMalloc(&wire[d], wire_bytes));
    }
    auto decode_state = [&](int d, int row) {
        auto* base = reinterpret_cast<float*>(decode[d]);
        constexpr size_t stride = decode_rows * decode_width;
        return handoff::State{base + row * decode_width, base + stride + row * decode_width,
                               reinterpret_cast<int*>(base + (1 + handoff::kBanks) * stride) + row, stride};
    };
    std::vector<uint8_t> source(decode_bytes), baseline(decode_bytes), packed(decode_bytes);
    for (size_t i = 0; i < source.size(); ++i)
        source[i] = (uint8_t) (i * 73 + (i >> 7) * 19);
    check(cudaSetDevice(1));
    check(cudaMemsetAsync(decode[1], 0, decode_bytes, stream[1]));
    check(cudaSetDevice(0));
    check(cudaMemcpyAsync(decode[0], source.data(), decode_bytes, cudaMemcpyHostToDevice, stream[0]));
    check(handoff::copy_peer(decode_state(0, 2), decode_state(1, 1), 1, decode_width,
                             ready[0][0], received, stream[0], stream[1]));
    check(cudaStreamSynchronize(stream[1]));
    check(cudaMemcpy(baseline.data(), decode[1], decode_bytes, cudaMemcpyDeviceToHost));
    check(cudaMemsetAsync(decode[1], 0, decode_bytes, stream[1]));
    check(cudaSetDevice(0));
    check(handoff::pack_decode(decode_state(0, 2), wire[0], decode_width, stream[0]));
    check(cudaEventRecord(ready[0][0], stream[0]));
    check(cudaMemsetAsync(decode[0], 0, decode_bytes, stream[0]));
    check(cudaSetDevice(1));
    check(cudaStreamWaitEvent(stream[1], ready[0][0], 0));
    check(handoff::receive_packed_decode(decode_state(1, 1), wire[0], wire[1], decode_width, stream[1]));
    check(cudaStreamSynchronize(stream[1]));
    check(cudaMemcpy(packed.data(), decode[1], decode_bytes, cudaMemcpyDeviceToHost));
    if (packed != baseline) {
        std::fprintf(stderr, "Packed decode boundary differs from the individual peer copies\n");
        return 1;
    }
    for (int d = 0; d < 2; ++d) {
        check(cudaSetDevice(d));
        check(cudaFree(decode[d]));
        check(cudaFree(wire[d]));
    }
    std::puts("Packed decode boundary matches individual peer copies");
    std::puts("Peer and pinned boundary bytes agree for all tested bank masks and tail rows");
}
