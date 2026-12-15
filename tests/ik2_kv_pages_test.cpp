#include "ik2_kv_pages.hpp"

namespace {
void expect(bool valid, const char* message) {
    if (valid) return;
    std::fprintf(stderr, "%s\n", message);
    std::exit(1);
}

void runtime(cudaError_t result) { expect(result == cudaSuccess, cudaGetErrorString(result)); }

unsigned char read_byte(ik2::kv_pages::Range& range, size_t offset) {
    unsigned char value;
    runtime(cudaMemcpy(&value, range.data() + offset, 1, cudaMemcpyDeviceToHost));
    return value;
}

void test_branches(int device) {
    using ik2::kv_pages::Pool;
    using ik2::kv_pages::Range;
    runtime(cudaSetDevice(device));
    runtime(cudaFree(nullptr));
    Pool pool;
    pool.init(device, 128ull << 20, 2ull << 20);
    expect(pool.add(8) == 8, "could not allocate test pages");
    const size_t page = pool.bytes();
    Range source(pool, 2 * page), first(pool, 2 * page), second(pool, 2 * page);
    source.grow(2);
    runtime(cudaMemset(source.data(), 51, 2 * page));
    runtime(cudaDeviceSynchronize());
    auto parked = source.detach(2);
    first.share_prefix(parked, 1);
    second.share_prefix(parked, 1);
    expect(pool.available() == 6, "prefix aliases allocated new physical pages");

    first.grow(2);
    second.grow(2);
    const auto* tail = reinterpret_cast<void*>(pool.dma(parked[1]));
    runtime(cudaMemcpy(first.data() + page, tail, 1024, cudaMemcpyDeviceToDevice));
    runtime(cudaMemcpy(second.data() + page, tail, 1024, cudaMemcpyDeviceToDevice));
    runtime(cudaMemset(first.data() + page + 1024, 123, page - 1024));
    runtime(cudaMemset(second.data() + page + 1024, 246, page - 1024));
    runtime(cudaDeviceSynchronize());
    source.attach(parked);
    expect(parked.empty() && pool.available() == 4, "the parked source did not transfer ownership on restore");
    source.trim(0);
    expect(pool.available() == 5 && read_byte(first, 0) == 51 && read_byte(second, page - 1) == 51,
           "releasing the restored source reclaimed a shared page");
    expect(read_byte(first, page + 1023) == 51 && read_byte(second, page + 1023) == 51
               && read_byte(first, page + 1024) == 123 && read_byte(second, page + 1024) == 246,
           "branches did not preserve the restored tail or overwrote another branch");
    first.trim(0);
    expect(pool.available() == 6 && read_byte(second, 0) == 51, "releasing one branch reclaimed a shared page");
    second.trim(0);
    expect(pool.available() == 8, "a page was leaked after the final branch was dropped");
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    ik2::kv_pages::check(cuInit(0), "initialize CUDA driver");
    bool ran = false;
    for (int device = 0; device < count; ++device) {
        int supported = 0;
        ik2::kv_pages::check(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_ADDRESS_MANAGEMENT_SUPPORTED,
                                                 device), "query CUDA virtual memory support");
        if (supported) {
            test_branches(device);
            ran = true;
        }
    }
    return ran ? 0 : 77;
}
