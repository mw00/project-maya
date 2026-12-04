// tools/test_iq_pack.py supplies split GGUFs, their pack and independent raw matrices.
#include "maya/artifact/gguf_reader.hpp"
#include "maya/core/layer.hpp"
#include "maya/core/native_dense.hpp"
#include "maya/core/weights.hpp"
#include "maya/kernels/bf16_gemv.hpp"
#include "maya/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>

namespace fs = std::filesystem;
using namespace maya::core;
using namespace maya::kernels;

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct DeviceFree {
    void operator()(void* data) const { cudaFree(data); }
};

template <typename T>
std::unique_ptr<T, DeviceFree> device_buffer(size_t count) {
    T* data = nullptr;
    check(cudaMalloc(&data, count * sizeof(T)));
    return std::unique_ptr<T, DeviceFree>(data);
}

void check_bytes(const fs::path& pack, const std::string& name, const void* data) {
    std::ifstream input(pack / (name + ".bin"), std::ios::binary);
    std::vector<char> want{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    std::vector<char> got(want.size());
    if (want.empty() || !data) throw std::runtime_error("missing matrix backing: " + name);
    check(cudaMemcpy(got.data(), data, got.size(), cudaMemcpyDeviceToHost));
    if (got != want) throw std::runtime_error("incorrect matrix backing: " + name);
}

void check_projection(const WeightRef& w, const char* name, cudaStream_t stream) {
    constexpr int tokens = 4;
    const int n_in = (int) w.ne0, n_out = (int) w.ne1;
    const bool native = w.native_data != nullptr;
    auto x = device_buffer<float>(tokens * n_in);
    auto y = device_buffer<float>(tokens * n_out);
    auto ref = device_buffer<float>(tokens * n_out);
    auto batched_scratch = native ? device_buffer<uint8_t>(native_q8_1_bytes(n_in, tokens)) : nullptr;
    std::vector<float> input(tokens * n_in), got(tokens * n_out), want(tokens * n_out);
    for (size_t i = 0; i < input.size(); ++i) input[i] = (1 + i % 23) * 0.006137f;
    check(cudaMemcpyAsync(x.get(), input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    for (int t = 0; t < tokens; ++t) {
        const float* xt = x.get() + t * n_in;
        float* rt = ref.get() + t * n_out;
        if (native) {
            native_quantize_q8_1(xt, w.native_q8_1, n_in, 1, stream);
            native_mmvq(w.native_type, w.native_data, w.native_q8_1, rt, n_in, n_out, 1, stream);
        } else {
            bf16_gemv_fp32_mmvf(xt, packed_bf16_matrix(w), rt, n_in, n_out, stream);
        }
        detail::project_dense_fp32(w, xt, w.native_q8_1, y.get() + t * n_out, n_in, n_out, 1, name, stream);
    }
    check(cudaMemcpyAsync(want.data(), ref.get(), want.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaMemcpyAsync(got.data(), y.get(), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (got != want || !std::isfinite(got.front()) || got.front() == 0)
        throw std::runtime_error(std::string("scalar projection mismatch: ") + name);
    check(cudaMemsetAsync(y.get(), 0xff, got.size() * sizeof(float), stream));
    if (native) native_quantize_q8_1(x.get(), batched_scratch.get(), n_in, tokens, stream);
    detail::project_dense_fp32(w, x.get(), batched_scratch.get(), y.get(), n_in, n_out, tokens, name, stream);
    check(cudaMemcpyAsync(got.data(), y.get(), got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check(cudaStreamSynchronize(stream));
    if (got != want) throw std::runtime_error(std::string("spec-4 projection mismatch: ") + name);
}

void check_coverage(const fs::path& pack, WeightTable& table, const ModelGeometry& geometry) {
    std::string err;
    if (!check_projection_backing(table, geometry, ProjectionPath::NativeOrBatched, err)) throw std::runtime_error(err);
    cudaStream_t stream = nullptr;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (const char* name : {"blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight",
                             "blk.3.attn_k.weight", "blk.3.attn_v.weight", "blk.3.attn_q.weight",
                             "blk.3.attn_output.weight"}) {
        const auto& w = *table.find(name);
        if (fs::exists(pack / (std::string(name) + ".bin")))
            check_bytes(pack, name, w.native_data ? w.native_data : packed_bf16_matrix(w));
        if (w.native_data && (w.resident || w.data))
            throw std::runtime_error(std::string("duplicate canonical upload: ") + name);
        check_projection(w, name, stream);
    }
    check(cudaStreamDestroy(stream));

    constexpr const char* name = "blk.0.ssm_out.weight";
    auto& w = const_cast<WeightRef&>(*table.find(name));
    const auto saved = w;
    auto rejected = [&] {
        if (check_projection_backing(table, geometry, ProjectionPath::NativeOrBatched, err) ||
            err.find(name) == std::string::npos)
            throw std::runtime_error("invalid projection did not fail coverage with its tensor name");
        w = saved;
    };
    w.data = nullptr;
    w.resident = false;
    rejected();
    w.kind = WeightKind::F16InF32;
    rejected();
    w.bytes -= sizeof(uint16_t);
    rejected();
    w.data = static_cast<const uint16_t*>(w.data) + 1;
    rejected();
    w.native_type = 8;  // A partial override must not fall through to otherwise valid BF16.
    rejected();
}
}

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "--empty") {
            const std::vector<std::string> shards{argv[2], argv[3]};
            std::set<std::string> served;
            std::string err;
            if (!maya::core::NativeDense::served_names(shards, true, served, err)) throw std::runtime_error(err);
            if (!served.empty()) throw std::runtime_error("BF16 must stay in the packed arena");
            WeightTable table;
            NativeDense dense;
            if (!dense.load(shards, table, err, true)) throw std::runtime_error(err);
            if (dense.tensor_count() || dense.weight_bytes()) throw std::runtime_error("unexpected native upload");
            if (dense.load(shards, table, err, true) || err != "native dense: already loaded")
                throw std::runtime_error("empty native overlay must also be loaded once");
            const auto geometry = ModelGeometry::from_gguf(maya::GgufFile(shards.front()));
            if (check_projection_backing(table, geometry, ProjectionPath::NativeOrBatched, err) ||
                err.find("blk.0.ffn_gate_shexp.weight") == std::string::npos)
                throw std::runtime_error("an empty overlay must not excuse missing projections");
            return 0;
        }
        const bool coverage = argc > 1 && std::string(argv[1]) == "--coverage";
        const int at = coverage ? 2 : 1;
        if (argc < 5) throw std::runtime_error("expected pack, two shards and expected native tensor names");
        const fs::path pack(argv[at]);
        const std::vector<std::string> shards{argv[at + 1], argv[at + 2]};
        const std::set<std::string> expected(argv + at + 3, argv + argc);
        std::set<std::string> served;
        std::string err;
        if (!maya::core::NativeDense::served_names(shards, true, served, err)) throw std::runtime_error(err);
        if (served != expected) {
            for (const auto& name : served) std::fprintf(stderr, "served: %s\n", name.c_str());
            throw std::runtime_error("native served_names disagrees with expected trunk views");
        }
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;

        WeightTable table;
        uint64_t bytes = 0;
        if (!table.pool_bytes(pack.string(), bytes, err, &served)) throw std::runtime_error(err);
        auto arena = device_buffer<uint8_t>(bytes);
        if (!table.load(pack.string(), arena.get(), bytes, err, &served)) throw std::runtime_error(err);
        NativeDense dense;
        if (!dense.load(shards, table, err, true)) throw std::runtime_error(err);
        if (dense.tensor_count() != expected.size()) throw std::runtime_error("wrong number of uploaded matrices");
        for (const auto& name : expected) {
            const auto* ref = table.find(name);
            if (!ref || ref->native_type != 8 || !ref->native_q8_1)
                throw std::runtime_error("incorrect native upload: " + name);
            check_bytes(pack, name, ref->native_data);
        }
        if (coverage) check_coverage(pack, table, ModelGeometry::from_gguf(maya::GgufFile(shards.front())));
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
