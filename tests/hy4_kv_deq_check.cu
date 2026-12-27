// tests/hy4_kv_deq_check.cu - compare kv_deq's 4-bit fast and legacy paths (NVFP4 bit-for-bit; RQ4 within 1 ULP).
// Build (hand): nvcc -O3 -arch=sm_120 -std=c++17 -Iinclude -Isrc/hy4 tests/hy4_kv_deq_check.cu \
//                    src/hy4/hy4_kernels.cu -o hy4_kv_deq_check
// Run twice with HY4_ATTN_4BIT_FAST=0 and =1, writing the outputs to files and comparing them.
#include "hy4_kernels.cuh"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = hy4::k;

int main(int argc, char** argv) {
    const char* outpath = argc > 1 ? argv[1] : "/tmp/kv_deq_check.bin";
    const int kvl = 512, rot = 64, ctx = 256;
    std::mt19937 rng(1234);
    FILE* f = std::fopen(outpath, "wb");
    if (!f) { std::perror("fopen"); return 1; }
    for (int fmt = 2; fmt <= 3; ++fmt) {
        const int rb = (int) k::kv_row_bytes(fmt, kvl, rot);
        std::vector<uint8_t> cache((size_t) ctx * rb);
        for (int r = 0; r < ctx; ++r) {
            uint8_t* p = cache.data() + (size_t) r * rb;
            for (int i = 0; i < 256; ++i) p[i] = (uint8_t) (rng() & 0xff);
            if (fmt == 2) {
                for (int i = 0; i < 16; ++i) p[256 + i] = (uint8_t) (0x18 + (rng() % 0x44));
            } else {
                ((__half*) p)[128] = __float2half(0.002f + 0.003f * (rng() % 10));
                for (int i = 258; i < 272; ++i) p[i] = 0;
            }
            for (int i = 0; i < rot; ++i) ((__half*) (p + 272))[i] = __float2half((float) ((int) (rng() % 2001) - 1000) * 0.001f);
        }
        uint8_t *dc = nullptr;
        uint16_t *dd = nullptr;
        cudaMalloc(&dc, cache.size());
        cudaMalloc(&dd, (size_t) 128 * 576 * 2);
        cudaMemcpy(dc, cache.data(), cache.size(), cudaMemcpyHostToDevice);
        k::KvHost hs{};
        // Direct range (no list); n not a multiple of 8 leaves tail warps beyond n
        {
            const int n = 61, k0 = 5;
            cudaMemset(dd, 0x5a, (size_t) n * 576 * 2);
            k::kv_deq((const uint16_t*) dc, 0, kvl, rot, k0, n, dd, 0, nullptr, 4, 0, hs, fmt);
            std::vector<uint16_t> h((size_t) n * 576);
            cudaMemcpy(h.data(), dd, h.size() * 2, cudaMemcpyDeviceToHost);
            std::fwrite(h.data(), 2, h.size(), f);
        }
        // List path (12 pools x 4 rows = 48 rows): ring-64 wrap and pools past kend (zero rows)
        {
            const int kpool = 4, npool = 12, n = npool * kpool, kend = 90;
            std::vector<int> list(npool);
            for (int i = 0; i < npool; ++i) list[i] = 2 + i * 9;   // last pools >= kend -> zero rows; others wrap 64
            int* dl = nullptr;
            cudaMalloc(&dl, list.size() * 4);
            cudaMemcpy(dl, list.data(), list.size() * 4, cudaMemcpyHostToDevice);
            cudaMemset(dd, 0xa5, (size_t) n * 576 * 2);
            k::kv_deq((const uint16_t*) dc, 64, kvl, rot, 0, n, dd, 0, dl, kpool, kend, hs, fmt);
            std::vector<uint16_t> h((size_t) n * 576);
            cudaMemcpy(h.data(), dd, h.size() * 2, cudaMemcpyDeviceToHost);
            std::fwrite(h.data(), 2, h.size(), f);
            cudaFree(dl);
        }
        cudaFree(dc);
        cudaFree(dd);
    }
    std::fclose(f);
    return 0;
}
