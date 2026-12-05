// The copy lane's own rate: a layer's prestaged experts' worth of bytes (160 blobs of 5.44 MB by default) copied from
// host memory to the card through the lane, k rounds, each timed from its first copy's submission to its mark; then
// the same bytes in blobs of another size, to tell a per-copy cost from a rate. Run on one card at a time
// (ONEAPI_DEVICE_SELECTOR), on an idle machine. usage: lane_rate [blobs] [blob bytes] [rounds] [small blob bytes]
#include "maya/sycl_queue.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const size_t blobs = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 160;
    const size_t blob = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 5440000;
    const int rounds = argc > 3 ? std::atoi(argv[3]) : 6;
    const size_t small = argc > 4 ? std::strtoul(argv[4], nullptr, 10) : 340000;
    maya::gpuport::require_gpu("lane_rate");
    sycl::queue q{sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};
    std::string why;
    std::unique_ptr<maya::gpuport::CopyLane> lane = maya::gpuport::CopyLane::open(q, why);
    if (lane == nullptr) {
        std::printf("SKIP: no copy lane on this card (%s)\n", why.c_str());
        return 77;
    }
    const size_t bytes = blobs * std::max(blob, small);
    unsigned char* host = static_cast<unsigned char*>(sycl::malloc_host(bytes, q));
    unsigned char* card = static_cast<unsigned char*>(sycl::malloc_device(bytes, q));
    if (host == nullptr || card == nullptr) {
        std::printf("no memory for %zu bytes\n", bytes);
        return 1;
    }
    for (size_t i = 0; i < bytes; ++i) host[i] = static_cast<unsigned char>(i * 7);
    q.memset(card, 0, bytes).wait_and_throw();
    std::printf("%s: %zu blobs, %zu rounds a size\n", q.get_device().get_info<sycl::info::device::name>().c_str(), blobs,
                rounds);
    for (size_t size : {blob, small}) {
        std::vector<double> ms;
        for (int r = 0; r < rounds + 1; ++r) {   // the first round is the warm-up, not kept
            lane->sync();
            q.wait();
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < blobs; ++i) lane->copy(card + i * size, host + i * size, size);
            sycl::event done = lane->mark();
            done.wait_and_throw();
            ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        double best = ms[1], sum = 0;
        for (int r = 1; r <= rounds; ++r) {
            best = std::min(best, ms[r]);
            sum += ms[r];
        }
        const double mb = blobs * size / 1e6;
        std::printf("  a blob of %8zu bytes: the best round %7.1f ms, the mean %7.1f ms: %5.2f GB/s, %6.3f ms a copy\n",
                    size, best, sum / rounds, mb / best, best / blobs);
    }
    sycl::free(host, q);
    sycl::free(card, q);
    return 0;
}
