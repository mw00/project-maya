#include "maya/core/device.hpp"
#include "maya/core/weights.hpp"

#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

namespace {

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

void check(cudaError_t result, const char* operation) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

struct TestPack {
    fs::path path;

    TestPack() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("maya-weight-copy-size-" + std::to_string(stamp));
        require(fs::create_directory(path), "could not create fixture directory");
    }

    ~TestPack() {
        std::error_code error;
        fs::remove_all(path, error);
        if (error) std::cerr << "fixture cleanup: " << error.message() << '\n';
    }
};

}  // namespace

int main(int argc, char** argv) try {
    require(argc == 3, "expected file ID and source byte count");
    const int file_id = std::stoi(argv[1]);
    const int source_bytes = std::stoi(argv[2]);
    require(file_id == -1 || file_id == 0, "invalid fixture file ID");
    require(source_bytes == 0 || source_bytes == 2 || source_bytes == 4 || source_bytes == 6,
            "invalid source byte count");

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::cout << "weight_copy_size_test needs a GPU\n";
        return 77;
    }

    constexpr int arena_bytes = 256;
    constexpr int destination_bytes = 4;
    constexpr char tensor[] = "test_bf16.weight";
    constexpr std::array<uint16_t, 3> input{0x3f80, 0xbf80, 0x4000};
    TestPack pack;
    {
        std::ofstream index(pack.path / "index.txt");
        index << "# align " << arena_bytes << " pool " << arena_bytes << " tensors 1\n"
              << tensor << ' ' << file_id << " 4 0 " << source_bytes << " 0 " << destination_bytes
              << " 2 1 0 0 1 0 0 0 0 0 0 0\n";
        index.close();
        require(bool(index), "could not write fixture index.txt");
    }
    if (file_id == 0) {
        std::ofstream dense(pack.path / "dense.bin", std::ios::binary);
        dense.write(reinterpret_cast<const char*>(input.data()), source_bytes);
        dense.close();
        require(bool(dense), "could not write fixture dense.bin");
    }

    maya::core::DeviceArena arena(arena_bytes);
    check(cudaMemset(arena.base(), 0, sizeof(input)), "clear test arena");
    maya::core::WeightTable weights;
    std::string error;
    const bool loaded = weights.load(pack.path.string(), arena.base(), arena.capacity(), error);
    std::array<uint16_t, 3> actual{};
    check(cudaMemcpy(actual.data(), arena.base(), sizeof(actual), cudaMemcpyDeviceToHost), "read test arena");

    const auto* weight = weights.find(tensor);
    if (source_bytes == destination_bytes) {
        require(loaded, "valid raw BF16 fixture failed: " + error);
        require(weight && weight->kind == maya::core::WeightKind::Bf16InF32 &&
                    weight->bytes == destination_bytes && weight->data == arena.base(),
                "wrong metadata for raw BF16 fixture");
        require(actual == std::array<uint16_t, 3>{input[0], input[1], 0}, "wrong raw BF16 bytes");
    } else {
        require(!loaded, "unequal raw copy sizes were accepted");
        require(error.find(tensor) != std::string::npos && error.find("source") != std::string::npos &&
                    error.find("destination") != std::string::npos,
                "expected tensor and copy-size context, got: " + error);
        require(weights.all().empty() && actual == std::array<uint16_t, 3>{},
                "rejected tensor changed the arena or table");
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
