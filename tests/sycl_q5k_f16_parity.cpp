// tests/sycl_q5k_f16_parity.cpp - the batched prompt path's FP16 form of Q5_K (src/platform/sycl_glm_prompt_f16.cpp,
// q5_k_f16, through mmq::to_f16) against the tree's own scalar dequantizer (maya::dequantize_q5_K), bit for bit.
//
// Blocks at random - the scale and the min as FP16 numbers of either sign from 2^-10 to 4 (the min zero in every
// second block, so that a value is its nibble alone), every other byte any pattern - from one block to twice the
// largest expert matrix of GLM Maya-L (a down matrix is 4096 x 2048: 32,768 blocks), the source at an even and at an
// odd address; a size that is not whole blocks, which the entry refuses; and the types the entry answers for.  Where a
// word differs, the kernel's own form run on the host says whether the kernel reads another value or sums another sum.
// The counts are printed, and any word that differs fails the test.
// It needs a GPU and no model.
#pragma clang fp contract(off)

#include <sycl/sycl.hpp>

#include <cuda_runtime.h>

#include "maya/artifact/dequant.hpp"
#include "maya/prefill/moe_mmq.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

namespace {

namespace mmq = maya::prefill::mmq;
constexpr int kType = 13, kBlockBytes = 176;

int failures = 0, checked = 0;

void expect(bool ok, const char* what) {
    ++checked;
    if (ok) return;
    ++failures;
    std::printf("FAILED: %s\n", what);
}

struct Block {
    uint8_t b[kBlockBytes];
};
static_assert(sizeof(Block) == kBlockBytes);

// a block at random; with no_min the min scale is zero
Block block(std::mt19937& rng, bool no_min) {
    Block x;
    for (int k = 0; k < 2; ++k) {
        uint16_t h = (uint16_t) (((5u + rng() % 13u) << 10) | (rng() & 0x3FFu) | ((rng() & 1u) << 15));   // 2^-10 to 4
        if (no_min && k == 1) h = 0;
        x.b[2 * k] = (uint8_t) h;
        x.b[2 * k + 1] = (uint8_t) (h >> 8);
    }
    for (int k = 4; k < kBlockBytes; ++k) x.b[k] = (uint8_t) rng();
    return x;
}

float half(uint32_t h) { return (float) __builtin_bit_cast(_Float16, (uint16_t) h); }

// the kernel's own form, value i of the block, on the host (its float too)
uint16_t twin(const uint8_t* b, int i, uint32_t& bits) {
    const int sb = i >> 5, l = i & 31, up = sb & 1;
    int sc, mn;
    const uint8_t* q = b + 4;
    if (sb < 4) { sc = q[sb] & 63; mn = q[sb + 4] & 63; }
    else { sc = (q[sb + 4] & 0xF) | ((q[sb - 4] >> 6) << 4); mn = (q[sb + 4] >> 4) | ((q[sb] >> 6) << 4); }
    const float d1 = half(b[0] | (b[1] << 8)) * (float) sc, m1 = half(b[2] | (b[3] << 8)) * (float) mn;
    const uint8_t qb = b[48 + 32 * (sb >> 1) + l];
    const uint32_t nib = up ? (qb >> 4) : (qb & 0xF);
    const uint32_t v = nib + (((b[16 + l] >> sb) & 1u) << 4);
    const float x = d1 * (float) v - m1;
    bits = __builtin_bit_cast(uint32_t, x);
    return maya_sycl_f2h_bits(x);
}

void one(int64_t blocks, bool odd, std::mt19937& rng) {
    std::vector<Block> src((size_t) blocks);
    for (int64_t b = 0; b < blocks; ++b) src[(size_t) b] = block(rng, (b & 1) != 0);
    const int64_t n = blocks * 256;
    std::vector<uint16_t> ref((size_t) n), got((size_t) n, 0xDead);
    std::vector<float> f(256);
    for (int64_t b = 0; b < blocks; ++b) {
        maya::dequantize_q5_K(src[(size_t) b].b, f.data());
        for (int k = 0; k < 256; ++k) ref[(size_t) b * 256 + k] = maya_sycl_f2h_bits(f[(size_t) k]);
    }
    uint8_t* dev = nullptr;
    uint16_t* out = nullptr;
    const size_t bytes = (size_t) blocks * kBlockBytes;
    if (cudaMalloc((void**) &dev, bytes + 1) != cudaSuccess || cudaMalloc((void**) &out, (size_t) n * 2) != cudaSuccess) {
        expect(false, "no memory on the card");
        cudaGetLastError();
        if (dev != nullptr) cudaFree(dev);
        if (out != nullptr) cudaFree(out);
        return;
    }
    const int off = odd ? 1 : 0;
    cudaMemcpy(dev + off, src.data(), bytes, cudaMemcpyHostToDevice);
    const bool taken = mmq::to_f16(kType, dev + off, out, n, nullptr);
    cudaStreamSynchronize(nullptr);
    cudaMemcpy(got.data(), out, (size_t) n * 2, cudaMemcpyDeviceToHost);
    int64_t differ = 0, first = -1;
    for (int64_t k = 0; k < n; ++k)
        if (got[(size_t) k] != ref[(size_t) k]) {
            ++differ;
            if (first < 0) first = k;
        }
    std::printf("%lld blocks (%lld values), the source at %s address: to_f16 %s; %lld of %lld words differ\n",
                (long long) blocks, (long long) n, odd ? "an odd" : "an even", taken ? "took them" : "refused them",
                (long long) differ, (long long) n);
    if (first >= 0) {
        const int64_t fb = first / 256;
        const uint8_t* b = src[(size_t) fb].b;
        maya::dequantize_q5_K(b, f.data());
        const uint32_t rf = __builtin_bit_cast(uint32_t, f[(size_t) (first % 256)]);
        uint32_t tf = 0;
        const uint16_t tw = twin(b, (int) (first % 256), tf);
        std::printf("  the first that differs: block %lld, value %lld: the card %04x, the scalar form %04x (its float %08x), the "
                    "kernel's form on the host %04x (its float %08x); the block's head:", (long long) fb,
                    (long long) (first % 256), got[(size_t) first], ref[(size_t) first], rf, tw, tf);
        for (int k = 0; k < 16; ++k) std::printf(" %02x", b[k]);
        std::printf("\n");
    }
    expect(taken, "to_f16 takes Q5_K");
    expect(differ == 0, "every FP16 word is the scalar dequantizer's bits");
    expect(!mmq::to_f16(kType, dev, out, n + 1, nullptr) && !mmq::to_f16(kType, dev, out, 0, nullptr),
           "a size that is not whole blocks, or nothing, is refused");
    cudaFree(dev);
    cudaFree(out);
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("no GPU for the test\n");
        return 77;
    }
    std::printf("device: %s\n",
                maya::sycl_compat::queue_of(nullptr).get_device().get_info<sycl::info::device::name>().c_str());
    expect(mmq::to_f16_supported(kType), "to_f16_supported answers for Q5_K");
    expect(mmq::to_f16_supported(16) && mmq::to_f16_supported(19) && mmq::to_f16_supported(22) &&
               mmq::to_f16_supported(23),
           "and for the i-quants, as before");
    expect(!mmq::to_f16_supported(12) && !mmq::to_f16_supported(14), "and for no other K-quant");
    const struct {
        int64_t blocks;
        bool odd;
    } cases[] = {{1, false}, {3, true}, {257, false}, {32768, true}, {65536, false}};
    std::mt19937 rng(13u);
    try {
        for (const auto& c : cases) one(c.blocks, c.odd, rng);
    } catch (const std::exception& x) {
        expect(false, x.what());
    }
    std::printf("%d checks, %d failed: %s\n", checked, failures,
                failures ? "sycl_q5k_f16_parity: FAILED" : "sycl_q5k_f16_parity: passed");
    return failures ? 1 : 0;
}
