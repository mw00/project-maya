// tools/test_iq_pack.py supplies split GGUFs, their pack and independent raw matrices.
#include "maya/core/native_dense.hpp"
#include "maya/core/weights.hpp"

#include <cuda_runtime.h>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    try {
        if (argc < 5) throw std::runtime_error("expected pack, two shards and expected native tensor names");
        const fs::path pack(argv[1]);
        const std::vector<std::string> shards{argv[2], argv[3]};
        const std::set<std::string> expected(argv + 4, argv + argc);
        std::set<std::string> served;
        std::string err;
        if (!maya::core::NativeDense::served_names(shards, true, served, err)) throw std::runtime_error(err);
        if (served != expected) {
            for (const auto& name : served) std::fprintf(stderr, "served: %s\n", name.c_str());
            throw std::runtime_error("native served_names disagrees with expected trunk views");
        }
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;

        maya::core::WeightTable table;
        uint64_t bytes = 0;
        if (!table.pool_bytes(pack.string(), bytes, err, &served)) throw std::runtime_error(err);
        void* arena = nullptr;
        if (cudaMalloc(&arena, bytes) != cudaSuccess) throw std::runtime_error("cannot allocate test arena");
        if (!table.load(pack.string(), arena, bytes, err, &served)) throw std::runtime_error(err);
        maya::core::NativeDense dense;
        if (!dense.load(shards, table, err, true)) throw std::runtime_error(err);
        if (dense.tensor_count() != expected.size()) throw std::runtime_error("wrong number of uploaded matrices");
        for (const auto& name : expected) {
            const auto* ref = table.find(name);
            std::ifstream input(pack / (name + ".bin"), std::ios::binary);
            std::vector<char> want{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
            std::vector<char> got(want.size());
            if (want.empty() || !ref || ref->native_type != 8 || !ref->native_q8_1 ||
                cudaMemcpy(got.data(), ref->native_data, got.size(), cudaMemcpyDeviceToHost) != cudaSuccess ||
                got != want) throw std::runtime_error("incorrect native upload: " + name);
        }
        cudaFree(arena);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
