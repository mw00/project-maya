#include "ik2_cuda_backend.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>

namespace {
int drained = 0;

void check(bool valid, const char* message) {
    if (!valid) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

void cuda_ok(cudaError_t status) { check(status == cudaSuccess, cudaGetErrorString(status)); }
void quiesce() { cuda_ok(cudaDeviceSynchronize()); ++drained; }

}  // namespace

int main(int argc, char** argv) {
    check(argc == 2, "expected a CUDA backend module path");
    std::string name = (std::filesystem::temp_directory_path() / "maya-ik2-reload-test-XXXXXX").string();
    check(mkdtemp(name.data()) != nullptr, "cannot create test directory");
    const std::filesystem::path dir(name);
    const auto watch = dir / "active.so", staged = dir / "staged.so";
    const auto publish = [&] {
        std::filesystem::copy_file(argv[1], staged);
        std::filesystem::rename(staged, watch);
    };
    ik2::CudaBackend backend;
    backend.watch(watch.string());
    check(!backend.refresh(quiesce) && !backend.api(), "a missing module should leave the built-in backend active");
    publish();
    check(backend.refresh(quiesce) && backend.api() && drained == 1, "initial load failed");
    const auto* first = backend.api();
    check(first->moe_combine_conv != &ik2::k::moe_combine_conv, "module resolved to the built-in symbol");
    check(!backend.refresh(quiesce) && drained == 1, "unchanged module reloaded");

    float* data = nullptr;
    int* inverse = nullptr;
    cuda_ok(cudaMalloc(&data, 10 * sizeof(float)));
    cuda_ok(cudaMalloc(&inverse, sizeof(int)));
    cuda_ok(cudaMemset(inverse, 0, sizeof(int)));
    auto run = [&] {
        const float values[10] = {2, 3, 0, 0, 0, 0, 0, 0, 1, -1};
        cuda_ok(cudaMemcpy(data, values, sizeof(values), cudaMemcpyHostToDevice));
        backend.api()->moe_combine_conv(data, inverse, data + 1, 1, 1, data + 2, data + 5, nullptr, data + 9, 0);
        float out = 0;
        cuda_ok(cudaMemcpy(&out, data + 9, sizeof(out), cudaMemcpyDeviceToHost));
        check(out == 6, "loaded CUDA kernel returned an incorrect result");
    };
    run();
    std::ofstream(staged) << "invalid CUDA backend";
    std::filesystem::rename(staged, watch);
    check(!backend.refresh(quiesce) && backend.api() == first && drained == 1, "bad module displaced the good one");
    run();
    publish();
    check(backend.refresh(quiesce) && backend.api() != first && drained == 2, "replacement module failed to load");
    run();
    cuda_ok(cudaFree(data));
    cuda_ok(cudaFree(inverse));
    std::filesystem::remove_all(dir);
}
