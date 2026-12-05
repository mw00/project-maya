// SYCL check of the clean dp4a header (engine/sycl/include/strata/kernels/dp4a_clean.hpp installed as strata/kernels/dp4a.hpp):
// STRATA_DP4A on the GPU against the byte-wise definition, over every (lane, a byte, b byte) and a random sweep, including a == b.
// build: icpx -fsycl -O2 -I<engine/sycl/include dir holding strata/kernels/dp4a.hpp> dp4a_sycl_test.cpp
//        add -DDPCT_COMPATIBILITY_TEMP=600 to exercise the software form.
#include "maya/qwen/kernels/dp4a.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

static int ref_dp4a(int a, int b, int c) {
    int64_t s = c;
    for (int k = 0; k < 4; ++k) s += (int64_t)(int8_t)((uint32_t)a >> (8 * k)) * (int64_t)(int8_t)((uint32_t)b >> (8 * k));
    return (int)(uint32_t)(uint64_t)s;
}

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s  DPCT_COMPATIBILITY_TEMP=%d\n", q.get_device().get_info<sycl::info::device::name>().c_str(), (int)DPCT_COMPATIBILITY_TEMP);
    const size_t N = (size_t)1 << 24;
    std::vector<int> A(N), B(N), C(N), R(N);
    uint64_t st = 0x9E3779B97F4A7C15ull;
    auto rnd = [&]() { st ^= st << 13; st ^= st >> 7; st ^= st << 17; return (uint32_t)(st >> 16); };
    uint64_t bad = 0, cases = 0;
    int* dA = sycl::malloc_device<int>(N, q);
    int* dB = sycl::malloc_device<int>(N, q);
    int* dC = sycl::malloc_device<int>(N, q);
    int* dR = sycl::malloc_device<int>(N, q);
    auto run = [&]() {
        q.memcpy(dA, A.data(), N * 4).wait();
        q.memcpy(dB, B.data(), N * 4).wait();
        q.memcpy(dC, C.data(), N * 4).wait();
        q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) {
            strata_spin_pause();
            dR[i] = MAYA_QWEN_DP4A(dA[i], dB[i], dC[i]);
        }).wait();
        q.memcpy(R.data(), dR, N * 4).wait();
        for (size_t i = 0; i < N; ++i) {
            ++cases;
            bad += R[i] != ref_dp4a(A[i], B[i], C[i]);
        }
    };
    // (lane, a byte, b byte): 4 * 65536 combinations x 64 repetitions with random other lanes and c
    for (int rep = 0; rep < 64; ++rep) {
        size_t i = 0;
        for (int lane = 0; lane < 4; ++lane)
            for (uint32_t xa = 0; xa < 256; ++xa)
                for (uint32_t xb = 0; xb < 256; ++xb, ++i) {
                    uint32_t a = rnd(), b = rnd();
                    a = (a & ~(0xffu << (8 * lane))) | (xa << (8 * lane));
                    b = (b & ~(0xffu << (8 * lane))) | (xb << (8 * lane));
                    A[i] = (int)a; B[i] = (int)b; C[i] = (int)rnd();
                }
        for (; i < N; ++i) { A[i] = (int)rnd(); B[i] = (int)rnd(); C[i] = (int)rnd(); if ((i & 7) == 0) B[i] = A[i]; if ((i & 15) == 1) C[i] = A[i]; }
        run();
    }
    std::printf("dp4a sycl: %llu cases, %llu mismatches\n", (unsigned long long)cases, (unsigned long long)bad);
    std::printf("%s\n", bad ? "FAILED" : "PASSED");
    sycl::free(dA, q); sycl::free(dB, q); sycl::free(dC, q); sycl::free(dR, q);
    return bad ? 1 : 0;
}
