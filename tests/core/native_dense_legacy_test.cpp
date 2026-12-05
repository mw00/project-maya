// Use host memory for uploads to exercise the real loaders and coverage without a GPU.
#ifndef MAYA_USE_HIP
#include "maya/artifact/gguf_reader.hpp"
#include "maya/core/layout.hpp"
#include "maya/core/native_dense.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

extern "C" cudaError_t __wrap_cudaMalloc(void** out, size_t bytes) {
    *out = std::malloc(bytes);
    return *out ? cudaSuccess : cudaErrorMemoryAllocation;
}

extern "C" cudaError_t __wrap_cudaFree(void* ptr) {
    std::free(ptr);
    return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaHostAlloc(void** out, size_t bytes, unsigned int) {
    return __wrap_cudaMalloc(out, bytes);
}

extern "C" cudaError_t __wrap_cudaFreeHost(void* ptr) {
    return __wrap_cudaFree(ptr);
}

extern "C" cudaError_t __wrap_cudaMemcpy(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
    if (kind != cudaMemcpyHostToDevice) return cudaErrorInvalidValue;
    std::memcpy(dst, src, bytes);
    return cudaSuccess;
}

extern "C" cudaError_t __wrap_cudaDeviceSynchronize() { return cudaSuccess; }

int main(int argc, char** argv) {
    using namespace maya::core;
    try {
        if (argc != 5) throw std::runtime_error("expected pack, two GGUF shards and a test case");
        const std::string pack = argv[1];
        const std::vector<std::string> shards{argv[2], argv[3]};
        const auto geometry = ModelGeometry::from_gguf(maya::GgufFile(shards.front()));
        std::set<std::string> served;
        std::string err;
        if (!NativeDense::served_names(shards, true, served, err)) throw std::runtime_error(err);
        const std::set<std::string> expected{"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.3.attn_q.weight"};
        if (served != expected) throw std::runtime_error("expected a partial native overlay");
        uint64_t bytes = 0;
        if (!WeightTable::pool_bytes(pack, bytes, err, &served)) throw std::runtime_error(err);
        std::vector<uint8_t> arena(bytes);
        WeightTable table;
        NativeDense overlay;
        if (!table.load(pack, arena.data(), bytes, err, &served) || !overlay.load(shards, table, err, true))
            throw std::runtime_error(err);
        if (overlay.tensor_count() != expected.size()) throw std::runtime_error("native overlay did not attach");
        const auto* qsa = table.find("blk.3.attn_output.weight");
        if (!qsa || !qsa->resident || !qsa->quantized() || qsa->native_data ||
            !qsa->data || static_cast<const uint8_t*>(qsa->data)[0] != 129)
            throw std::runtime_error("expected packed canonical QSA output beside the native query");

        const std::string test_case = argv[4];
        const auto* shared = table.find("blk.0.ffn_down_shexp.weight");
        if (!shared) throw std::runtime_error("missing shared down fixture");
        auto& down = const_cast<WeightRef&>(*shared);
        if (test_case == "shape-only") {
            down.resident = false;
            down.data = nullptr;
            down.bytes = 0;
        } else if (test_case == "bad-plane") {
            down.codes_bytes -= sizeof(float);
            down.scales_bytes += sizeof(float);
        } else if (test_case == "partial-override") {
            down.native_type = 8;
        } else if (test_case == "qsa-s2") {
            auto& w = const_cast<WeightRef&>(*qsa);
            w.code_bits = 2;
            w.code_bias = -1;
            w.group_elems = 64;
            w.codes_bytes = w.elements / 4;
            w.scales_bytes = (w.elements / 64) * sizeof(float);
            w.bytes = w.codes_bytes + w.scales_bytes;
        } else if (test_case != "scalar" && test_case != "strict") {
            throw std::runtime_error("unknown test case: " + test_case);
        }
        const auto path = test_case == "strict" ? ProjectionPath::NativeOrBatched : ProjectionPath::Scalar;
        if (!check_projection_backing(table, geometry, path, err)) throw std::runtime_error(err);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
#endif
