// tests/sycl_mv_q4k_parity.cpp - src/platform/sycl_glm_mv_q4k.cpp against mv()'s own kernel for Q4_K, bit for bit.
//
// For the shapes of GLM Maya-XS's dense Q4_K products and others (a short row, an odd row count, a long row), with and
// without a bias and with a scale other than one: the door without its setting (mv_q4k_forced) writes one output and
// mv() - the setting off - writes another from the same weights and activation; every sum must be the same bits.  A
// batch of three jobs goes through both the same way.  A batch that holds a job of two columns is not taken by the
// door, nor a row with an odd number of weight blocks; with the skip flag set the door's kernels leave the output
// alone.  The counts are printed, and any sum that differs fails the test.
// It needs a GPU and no model.
#include <sycl/sycl.hpp>

#include <cuda_runtime.h>

#include "maya/kernels/glm_fast.hpp"
#include "maya/sycl_compat/glm/maya_glm_sycl.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <vector>

namespace {

namespace fk = maya::kernels::glmf;
using maya::sycl_compat::glm::mv_q4k_forced;

constexpr int kQK = 256, kBlockBytes = 144;
constexpr int kFill = 0xA5;

int failures = 0, checked = 0;

void expect(bool ok, const char* what) {
    ++checked;
    if (ok) return;
    ++failures;
    std::printf("FAILED: %s\n", what);
}

uint16_t bits_of(float x) { return sycl::bit_cast<uint16_t, sycl::half>(sycl::half(x)); }

struct Problem {
    int n_out = 0, n_in = 0;
    std::vector<uint8_t> w;      // n_out rows of n_in / 256 Q4_K blocks
    std::vector<block_q8_1> x;   // n_in / 32 q8_1 blocks
};

Problem problem(int n_out, int n_in, std::mt19937& rng) {
    Problem p;
    p.n_out = n_out, p.n_in = n_in;
    p.w.resize((size_t) n_out * (n_in / kQK) * kBlockBytes);
    for (uint8_t& v : p.w) v = (uint8_t) rng();
    for (size_t off = 0; off < p.w.size(); off += kBlockBytes)
        for (int h = 0; h < 2; ++h) {
            const uint16_t finite = (uint16_t) (rng() % 0x7800u);
            std::memcpy(p.w.data() + off + 2 * h, &finite, 2);
        }
    p.x.resize((size_t) n_in / 32);
    for (block_q8_1& b : p.x) {
        for (int i = 0; i < 32; ++i) b.qs[i] = (int8_t) ((int) (rng() % 255) - 127);
        const uint16_t d = bits_of(0.004f * (float) ((int) (rng() % 500) + 1));
        const uint16_t s = bits_of((float) ((int) (rng() % 2000) - 1000));
        std::memcpy(&b.ds, &d, 2);
        std::memcpy((char*) &b.ds + 2, &s, 2);
    }
    return p;
}

struct OnCard {
    uint8_t* w = nullptr;
    block_q8_1* x = nullptr;
    float* y[2] = {nullptr, nullptr};   // [0]: the door's output, [1]: mv()'s
    float* bias = nullptr;              // nullptr: none
    int n_out = 0, n_in = 0;
};

bool upload(OnCard& d, const Problem& p, bool with_bias, std::mt19937& rng) {
    d.n_out = p.n_out, d.n_in = p.n_in;
    const size_t rows = (size_t) p.n_out * sizeof(float);
    if (cudaMalloc((void**) &d.w, p.w.size()) != cudaSuccess) return false;
    if (cudaMalloc((void**) &d.x, p.x.size() * sizeof(block_q8_1)) != cudaSuccess) return false;
    if (cudaMalloc((void**) &d.y[0], rows) != cudaSuccess || cudaMalloc((void**) &d.y[1], rows) != cudaSuccess)
        return false;
    if (with_bias) {
        std::vector<float> bias(p.n_out);
        for (float& b : bias) b = 0.25f * (float) ((int) (rng() % 41) - 20);
        if (cudaMalloc((void**) &d.bias, rows) != cudaSuccess) return false;
        if (cudaMemcpy(d.bias, bias.data(), rows, cudaMemcpyHostToDevice) != cudaSuccess) return false;
    }
    return cudaMemcpy(d.w, p.w.data(), p.w.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d.x, p.x.data(), p.x.size() * sizeof(block_q8_1), cudaMemcpyHostToDevice) == cudaSuccess;
}

void release(OnCard& d) {
    cudaFree(d.w);
    cudaFree(d.x);
    cudaFree(d.y[0]);
    cudaFree(d.y[1]);
    cudaFree(d.bias);
    d = OnCard{};
}

fk::MvJob job(const OnCard& d, float alpha, int side) {
    fk::MvJob J{};
    J.w = d.w;
    J.xq = d.x;
    J.y = d.y[side];
    J.bias = d.bias;
    J.alpha = alpha;
    J.type = 12;
    J.n_in = d.n_in;
    J.n_out = d.n_out;
    return J;
}

void paint(const OnCard& d) {
    const size_t rows = (size_t) d.n_out * sizeof(float);
    cudaMemset(d.y[0], kFill, rows);
    cudaMemset(d.y[1], kFill, rows);
}

std::vector<float> read(const float* dev, int n) {
    std::vector<float> v((size_t) n);
    cudaMemcpy(v.data(), dev, (size_t) n * sizeof(float), cudaMemcpyDeviceToHost);
    return v;
}

size_t differing(const OnCard& d) {
    const std::vector<float> a = read(d.y[0], d.n_out), b = read(d.y[1], d.n_out);
    size_t n = 0;
    for (int r = 0; r < d.n_out; ++r) n += std::memcmp(&a[r], &b[r], 4) != 0;
    return n;
}

bool painted(const OnCard& d) {
    const std::vector<float> a = read(d.y[0], d.n_out);
    return std::memcmp(a.data(), std::vector<float>((size_t) d.n_out, sycl::bit_cast<float>(kFill * 0x01010101u)).data(),
                       (size_t) d.n_out * sizeof(float)) == 0;
}

// one job through the door and through mv()
void one(const Problem& p, float alpha, bool with_bias, std::mt19937& rng) {
    OnCard d;
    if (!upload(d, p, with_bias, rng)) {
        expect(false, "no memory on the card");
        cudaGetLastError();
        release(d);
        return;
    }
    paint(d);
    const fk::MvJob mine = job(d, alpha, 0), theirs = job(d, alpha, 1);
    const bool taken = mv_q4k_forced(&mine, 1, nullptr, nullptr);
    const bool ran = fk::mv(&theirs, 1, nullptr);
    const size_t differ = taken ? differing(d) : 0;
    std::printf("%6d rows x %5d in, scale %.2f%s: the door %s, mv() %s; %zu of %d sums differ\n", p.n_out, p.n_in, alpha,
                with_bias ? ", a bias" : "", taken ? "took it" : "did not take it", ran ? "ran" : "FAILED", differ, p.n_out);
    expect(taken == ((p.n_in / kQK) % 2 == 0), "the door takes a row of an even number of weight blocks, and no other");
    expect(ran, "mv() ran");
    expect(taken ? differ == 0 : painted(d), taken ? "every sum the same bits" : "not taken: the output left alone");
    release(d);
}

// three jobs in one batch, through both
void batched(std::mt19937& rng) {
    const int shapes[3][2] = {{512, 4096}, {257, 1536}, {130, 7680}};
    const float scales[3] = {1.0f, 1.0f, 0.5f};
    OnCard d[3];
    fk::MvJob J[3], K[3];
    bool up = true;
    for (int i = 0; i < 3; ++i) {
        up = upload(d[i], problem(shapes[i][0], shapes[i][1], rng), i != 1, rng) && up;
        paint(d[i]);
        J[i] = job(d[i], scales[i], 0);
        K[i] = job(d[i], scales[i], 1);
    }
    expect(up, "no memory on the card");
    if (up) {
        const bool taken = mv_q4k_forced(J, 3, nullptr, nullptr);
        const bool ran = fk::mv(K, 3, nullptr);
        size_t differ = 0;
        for (int i = 0; i < 3; ++i) differ += differing(d[i]);
        std::printf("a batch of three jobs: the door %s, mv() %s; %zu sums differ\n", taken ? "took it" : "did not take it",
                    ran ? "ran" : "FAILED", differ);
        expect(taken && ran && differ == 0, "a batch of three jobs: every sum the same bits");

        K[1].ncol = 2;
        K[1].xq_cstride = (int64_t) (d[1].n_in / 32) * sizeof(block_q8_1);
        K[1].y_cstride = d[1].n_out;
        paint(d[0]);
        paint(d[1]);
        paint(d[2]);
        const bool mixed = mv_q4k_forced(K, 3, nullptr, nullptr);
        expect(!mixed && painted(d[0]) && painted(d[1]) && painted(d[2]),
               "a batch with a job of two columns is not taken, and nothing is written");

        int* skip = nullptr;
        if (cudaMalloc((void**) &skip, 4) == cudaSuccess) {
            cudaMemset(skip, 1, 4);
            paint(d[0]);
            const bool skipped = mv_q4k_forced(&J[0], 1, skip, nullptr);
            expect(skipped && painted(d[0]), "with the skip flag set the door's kernels leave the output alone");
            cudaFree(skip);
        } else {
            cudaGetLastError();
            expect(false, "no memory on the card for the skip flag");
        }
    }
    for (int i = 0; i < 3; ++i) release(d[i]);
}

}  // namespace

int main() {
    if (std::getenv("MAYA_GLM_INTEL_MV_Q4K") != nullptr) {   // (mv() below is to be the library's own kernel)
        std::printf("MAYA_GLM_INTEL_MV_Q4K is set in this environment, so mv() would take the door itself - unset it for "
                    "the test\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("no GPU for the test\n");
        return 77;
    }
    std::printf("device: %s\n", maya::sycl_compat::queue_of(nullptr).get_device().get_info<sycl::info::device::name>().c_str());
    struct Shape {
        int n_out, n_in;
        float alpha;
        bool bias;
    };
    const Shape shapes[] = {
        {2048, 4096, 1.0f, false}, {512, 4096, 1.0f, false},  {1536, 4096, 1.0f, false},  {16384, 1536, 1.0f, false},
        {4096, 16384, 1.0f, false}, {4096, 2048, 1.0f, false}, {7, 512, 1.0f, false},     {33, 1024, 0.5f, true},
        {130, 7680, 1.0f, true},    {1, 512, 1.0f, false},     {1000, 512, 1.0f, true},   {257, 1536, 1.0f, true},
        {9, 256, 1.0f, false},      {9, 768, 1.0f, false},
    };
    std::mt19937 rng(7u);
    try {
        for (const Shape& s : shapes) one(problem(s.n_out, s.n_in, rng), s.alpha, s.bias, rng);
        batched(rng);
    } catch (const std::exception& x) {
        expect(false, x.what());
    }
    std::printf("%d checks, %d failed: %s\n", checked, failures,
                failures ? "sycl_mv_q4k_parity: FAILED" : "sycl_mv_q4k_parity: passed");
    return failures ? 1 : 0;
}
