// tests/sycl_hc_wide_parity.cpp - src/platform/sycl_glm_hc_wide.cpp against hc()'s own kernel, bit for bit.
//
// For n_embd 4096 (GLM Maya-XS's) and the smaller widths the door takes, with the previous block's output and without,
// with the gates in buffers of their own and where post and comb are post_in and comb_in, with the released epsilon and
// a large one, with one Sinkhorn iteration and with twenty: the door without its setting (hc_wide_forced) writes one
// output and hc() - the setting off - writes another from the same inputs; the mixed stream, its q8_1, the new residual
// and the three gates must be the same bits.  A width that is not a multiple of 256 is not taken and left alone.  The
// counts are printed, and any word that differs fails the test.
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
using maya::sycl_compat::glm::hc_wide_forced;

constexpr int kHc = 4, kMix = 24, kFill = 0xA5;

int failures = 0, checked = 0;

void expect(bool ok, const char* what) {
    ++checked;
    if (ok) return;
    ++failures;
    std::printf("FAILED: %s\n", what);
}

struct Case {
    int n_embd, iters;
    float hc_eps;
    bool block_out, aliased;
};

struct Inputs {
    std::vector<float> R, block_out, comb_in, post_in, w_scale, w_base, norm_w;
    std::vector<uint16_t> w_fn;   // BF16, truncated
};

Inputs inputs(const Case& c, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Inputs p;
    const int n = c.n_embd, hc_dim = kHc * n;
    for (int i = 0; i < hc_dim; ++i) p.R.push_back(nd(rng));
    for (int i = 0; i < n; ++i) p.block_out.push_back(0.5f * nd(rng));
    for (int d = 0; d < kHc; ++d) {
        std::vector<float> w(kHc);
        float sum = 0.0f;
        for (int s = 0; s < kHc; ++s) {
            w[s] = (float) (rng() % 1000) / 1000.0f + 0.05f;
            sum += w[s];
        }
        for (int s = 0; s < kHc; ++s) p.comb_in.push_back(w[s] / sum);
    }
    for (int i = 0; i < kHc; ++i) p.post_in.push_back(0.5f + (float) (rng() % 1000) / 1000.0f);
    p.w_fn.resize((size_t) kMix * hc_dim);
    for (uint16_t& v : p.w_fn) v = (uint16_t) (sycl::bit_cast<uint32_t>(0.02f * nd(rng)) >> 16);
    for (int i = 0; i < 3; ++i) p.w_scale.push_back(1.0f + 0.1f * nd(rng));
    for (int i = 0; i < kMix; ++i) p.w_base.push_back(0.1f * nd(rng));
    for (int i = 0; i < n; ++i) p.norm_w.push_back(1.0f + 0.2f * nd(rng));
    return p;
}

struct OnCard {
    float *R = nullptr, *block_out = nullptr, *comb_in = nullptr, *post_in = nullptr, *w_scale = nullptr, *w_base = nullptr,
          *norm_w = nullptr;
    uint16_t* w_fn = nullptr;
};

struct Side {
    float *comb_in = nullptr, *post_in = nullptr;   // the side's own where they are its comb and post
    float *R_new = nullptr, *x = nullptr, *pre = nullptr, *post = nullptr, *comb = nullptr, *part = nullptr;
    void* xq = nullptr;
    unsigned int* counter = nullptr;
};

bool upload(OnCard& d, const Inputs& p, int n) {
    const size_t f = sizeof(float);
    const bool ok = cudaMalloc((void**) &d.R, (size_t) kHc * n * f) == cudaSuccess &&
                    cudaMalloc((void**) &d.block_out, (size_t) n * f) == cudaSuccess &&
                    cudaMalloc((void**) &d.comb_in, kHc * kHc * f) == cudaSuccess &&
                    cudaMalloc((void**) &d.post_in, kHc * f) == cudaSuccess &&
                    cudaMalloc((void**) &d.w_fn, p.w_fn.size() * sizeof(uint16_t)) == cudaSuccess &&
                    cudaMalloc((void**) &d.w_scale, 3 * f) == cudaSuccess && cudaMalloc((void**) &d.w_base, kMix * f) == cudaSuccess &&
                    cudaMalloc((void**) &d.norm_w, (size_t) n * f) == cudaSuccess;
    return ok && cudaMemcpy(d.R, p.R.data(), p.R.size() * f, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d.block_out, p.block_out.data(), p.block_out.size() * f, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d.comb_in, p.comb_in.data(), p.comb_in.size() * f, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d.post_in, p.post_in.data(), p.post_in.size() * f, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d.w_fn, p.w_fn.data(), p.w_fn.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d.w_scale, p.w_scale.data(), p.w_scale.size() * f, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d.w_base, p.w_base.data(), p.w_base.size() * f, cudaMemcpyHostToDevice) == cudaSuccess &&
           cudaMemcpy(d.norm_w, p.norm_w.data(), p.norm_w.size() * f, cudaMemcpyHostToDevice) == cudaSuccess;
}

bool make_side(Side& S, const OnCard& d, const Case& c, const Inputs& p) {
    const size_t f = sizeof(float);
    const int n = c.n_embd, chunks = kHc * n / 512;
    const bool ok = cudaMalloc((void**) &S.R_new, (size_t) kHc * n * f) == cudaSuccess &&
                    cudaMalloc((void**) &S.x, (size_t) n * f) == cudaSuccess &&
                    cudaMalloc(&S.xq, (size_t) (n / 32) * sizeof(block_q8_1)) == cudaSuccess &&
                    cudaMalloc((void**) &S.pre, kHc * f) == cudaSuccess && cudaMalloc((void**) &S.post, kHc * f) == cudaSuccess &&
                    cudaMalloc((void**) &S.comb, kHc * kHc * f) == cudaSuccess &&
                    cudaMalloc((void**) &S.part, (size_t) chunks * 25 * f) == cudaSuccess &&
                    cudaMalloc((void**) &S.counter, sizeof(unsigned long long)) == cudaSuccess;
    if (!ok) return false;
    S.comb_in = d.comb_in;
    S.post_in = d.post_in;
    if (c.aliased) {
        S.comb = S.comb_in = S.comb;
        S.post = S.post_in = S.post;
    }
    cudaMemset(S.counter, 0, sizeof(unsigned long long));
    cudaMemset(S.R_new, kFill, (size_t) kHc * n * f);
    cudaMemset(S.x, kFill, (size_t) n * f);
    cudaMemset(S.xq, kFill, (size_t) (n / 32) * sizeof(block_q8_1));
    cudaMemset(S.pre, kFill, kHc * f);
    cudaMemset(S.post, kFill, kHc * f);
    cudaMemset(S.comb, kFill, kHc * kHc * f);
    cudaMemset(S.part, kFill, (size_t) chunks * 25 * f);
    return !c.aliased ||
           (cudaMemcpy(S.comb, p.comb_in.data(), p.comb_in.size() * f, cudaMemcpyHostToDevice) == cudaSuccess &&
            cudaMemcpy(S.post, p.post_in.data(), p.post_in.size() * f, cudaMemcpyHostToDevice) == cudaSuccess);
}

void release(OnCard& d, Side& S) {
    cudaFree(d.R);
    cudaFree(d.block_out);
    cudaFree(d.comb_in);
    cudaFree(d.post_in);
    cudaFree(d.w_fn);
    cudaFree(d.w_scale);
    cudaFree(d.w_base);
    cudaFree(d.norm_w);
    cudaFree(S.R_new);
    cudaFree(S.x);
    cudaFree(S.xq);
    cudaFree(S.pre);
    cudaFree(S.post);
    cudaFree(S.comb);
    cudaFree(S.part);
    cudaFree(S.counter);
    d = OnCard{};
    S = Side{};
}

fk::HcArgs args(const OnCard& d, const Side& S, const Case& c) {
    fk::HcArgs a{};
    a.block_out = c.block_out ? d.block_out : nullptr;
    a.R_old = d.R;
    a.R_new = S.R_new;
    a.post_in = S.post_in;
    a.comb_in = S.comb_in;
    a.pre = S.pre;
    a.post = S.post;
    a.comb = S.comb;
    a.w_fn = d.w_fn;
    a.w_scale = d.w_scale;
    a.w_base = d.w_base;
    a.norm_w = d.norm_w;
    a.norm_eps = 1e-5f;
    a.hc_eps = c.hc_eps;
    a.iters = c.iters;
    a.n_embd = c.n_embd;
    a.x = S.x;
    a.xq = S.xq;
    a.part = S.part;
    a.counter = S.counter;
    return a;
}

std::vector<uint8_t> read(const void* dev, size_t bytes) {
    std::vector<uint8_t> v(bytes);
    cudaMemcpy(v.data(), dev, bytes, cudaMemcpyDeviceToHost);
    return v;
}

size_t differing(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    size_t n = 0;
    for (size_t i = 0; i + 4 <= a.size(); i += 4) n += std::memcmp(a.data() + i, b.data() + i, 4) != 0;
    return n;
}

bool painted(const std::vector<uint8_t>& v) {
    for (uint8_t x : v)
        if (x != kFill) return false;
    return true;
}

void one(const Case& c, std::mt19937& rng) {
    const Inputs p = inputs(c, rng);
    OnCard d;
    Side A, B;
    const bool up = upload(d, p, c.n_embd) && make_side(A, d, c, p) && make_side(B, d, c, p);
    if (!up) {
        expect(false, "no memory on the card");
        cudaGetLastError();
        release(d, A);
        release(d, B);
        return;
    }
    const fk::HcArgs mine = args(d, A, c), theirs = args(d, B, c);
    const bool taken = hc_wide_forced(&mine, nullptr);
    fk::hc(theirs, nullptr);
    cudaStreamSynchronize(nullptr);
    const size_t f = sizeof(float);
    const size_t xq_bytes = (size_t) (c.n_embd / 32) * sizeof(block_q8_1);
    const std::vector<uint8_t> x[2] = {read(A.x, (size_t) c.n_embd * f), read(B.x, (size_t) c.n_embd * f)};
    const std::vector<uint8_t> xq[2] = {read(A.xq, xq_bytes), read(B.xq, xq_bytes)};
    const std::vector<uint8_t> gates[2] = {
        [&] {
            std::vector<uint8_t> v;
            for (const std::vector<uint8_t>& w :
                 {read(A.pre, kHc * f), read(A.post, kHc * f), read(A.comb, kHc * kHc * f)})
                v.insert(v.end(), w.begin(), w.end());
            return v;
        }(),
        [&] {
            std::vector<uint8_t> v;
            for (const std::vector<uint8_t>& w :
                 {read(B.pre, kHc * f), read(B.post, kHc * f), read(B.comb, kHc * kHc * f)})
                v.insert(v.end(), w.begin(), w.end());
            return v;
        }()};
    size_t differ = differing(x[0], x[1]) + differing(xq[0], xq[1]) + differing(gates[0], gates[1]);
    const size_t words = (size_t) c.n_embd + xq_bytes / 4 + kHc + kHc + kHc * kHc;
    if (c.block_out) {
        differ += differing(read(A.R_new, (size_t) kHc * c.n_embd * f), read(B.R_new, (size_t) kHc * c.n_embd * f));
    }
    std::printf("n_embd %4d, iters %2d, hc_eps %.0e, %s, %s: the door %s, hc() ran; ", c.n_embd, c.iters, (double) c.hc_eps,
                c.block_out ? "with the block's output" : "R as the residual",
                c.aliased ? "the gates over their inputs" : "the gates apart", taken ? "took it" : "did not take it");
    if (taken) std::printf("%zu of %zu words differ\n", differ, words);
    else std::printf("its outputs left alone\n");
    expect(taken == (c.n_embd % 256 == 0), "the door takes a width that is a multiple of 256 up to 4096, and no other");
    expect(taken ? differ == 0 : painted(x[0]) && painted(xq[0]) && painted(gates[0]) && painted(read(A.R_new, (size_t) kHc * c.n_embd * f)),
           taken ? "every word the same bits" : "not taken: the outputs left alone");
    release(d, A);
    release(d, B);
}

}  // namespace

int main() {
    if (std::getenv("MAYA_GLM_INTEL_HC_WIDE") != nullptr) {   // (hc() below is to be the engine's own kernel)
        std::printf("MAYA_GLM_INTEL_HC_WIDE is set in this environment, so hc() would take the door itself - unset it "
                    "for the test\n");
        return 77;
    }
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
        std::printf("no GPU for the test\n");
        return 77;
    }
    std::printf("device: %s\n",
                maya::sycl_compat::queue_of(nullptr).get_device().get_info<sycl::info::device::name>().c_str());
    const Case cases[] = {
        {4096, 20, 1e-6f, true, false}, {4096, 20, 1e-6f, false, false}, {4096, 20, 1e-6f, true, true},
        {4096, 3, 1e-2f, true, false},  {2048, 20, 1e-6f, true, true},   {1024, 1, 1e-6f, true, false},
        {512, 20, 1e-6f, false, true},  {1920, 20, 1e-6f, true, false},
    };
    std::mt19937 rng(11u);
    try {
        for (const Case& c : cases) one(c, rng);
    } catch (const std::exception& x) {
        expect(false, x.what());
    }
    std::printf("%d checks, %d failed: %s\n", checked, failures,
                failures ? "sycl_hc_wide_parity: FAILED" : "sycl_hc_wide_parity: passed");
    return failures ? 1 : 0;
}
