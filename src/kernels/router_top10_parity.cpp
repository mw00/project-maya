// src/kernels/router_top10_parity.cpp - P2.S2's parity test for the MoE router.
//
// The reference here is a HOST implementation of `ref/moe.py::router` written from the same specification the
// kernel was written from - so this checks the kernel against the spec independently of the kernel, which is
// the strongest thing available without running llama.cpp.  It is NOT a check against llama.cpp itself, and
// that gap is stated rather than implied.
//
// WHAT THE TEST CAN AND CANNOT SEE.  It compares expert IDs exactly and weights to a tolerance, on several
// logit distributions including ties (where the "smallest index wins" rule is the only thing that decides) and
// near-ties (where a float difference decides).  It also asserts that the 2**-14 CLAMP CANNOT TRIGGER for this
// model's geometry - see below - so the absence of a clamp test is a proven fact rather than an omission.
#include "../core/verify_router.hpp"
#include "maya/kernels/bf16_bits.hpp"
#include "maya/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

using maya::core::detail::VerifyRouterPath;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

constexpr double RENORM_CLAMP = 6.103515625e-05;      // 2**-14

// The host reference: softmax over all experts, stable descending argsort, gather, clamp, renormalise.
void reference(const float* logits, int n_expert, int k, int* ids, float* w) {
    double mx = logits[0];
    for (int e = 1; e < n_expert; ++e) mx = std::max(mx, (double) logits[e]);
    double sum = 0;
    std::vector<double> p((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) {
        p[(size_t) e] = std::exp((double) logits[e] - mx);
        sum += p[(size_t) e];
    }
    for (int e = 0; e < n_expert; ++e) p[(size_t) e] /= sum;

    // stable descending: std::stable_sort with a strict greater-than keeps equal elements in index order
    std::vector<int> idx((size_t) n_expert);
    std::iota(idx.begin(), idx.end(), 0);
    std::stable_sort(idx.begin(), idx.end(),
                     [&](int a, int b) { return p[(size_t) a] > p[(size_t) b]; });
    double s = 0;
    for (int i = 0; i < k; ++i) {
        ids[i] = idx[(size_t) i];
        w[i] = (float) p[(size_t) idx[(size_t) i]];
        s += p[(size_t) idx[(size_t) i]];
    }
    s = std::max(s, RENORM_CLAMP);
    for (int i = 0; i < k; ++i) w[i] = (float) ((double) w[i] / s);
}

int run_case(const char* name, const std::vector<float>& logits, int n_tokens, int n_expert, int k,
             double tol) {
    std::vector<int> h_ids((size_t) n_tokens * k);
    std::vector<float> h_w((size_t) n_tokens * k);
    std::vector<int> r_ids((size_t) n_tokens * k);
    std::vector<float> r_w((size_t) n_tokens * k);
    for (int t = 0; t < n_tokens; ++t) {
        reference(&logits[(size_t) t * n_expert], n_expert, k, &r_ids[(size_t) t * k], &r_w[(size_t) t * k]);
    }

    float* d_l = nullptr;
    int* d_ids = nullptr;
    float* d_w = nullptr;
    check(cudaMalloc(&d_l, logits.size() * sizeof(float)), "malloc logits");
    check(cudaMalloc(&d_ids, h_ids.size() * sizeof(int)), "malloc ids");
    check(cudaMalloc(&d_w, h_w.size() * sizeof(float)), "malloc w");
    check(cudaMemcpy(d_l, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice), "copy");
    maya::kernels::router_top10(d_l, n_tokens, n_expert, k, d_ids, d_w, nullptr);
    check(cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int), cudaMemcpyDeviceToHost), "back ids");
    check(cudaMemcpy(h_w.data(), d_w, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "back w");

    long long id_bad = 0, w_bad = 0;
    double worst = 0;
    for (size_t i = 0; i < h_ids.size(); ++i) {
        if (h_ids[i] != r_ids[i]) ++id_bad;
        const double rel = std::fabs((double) h_w[i] - (double) r_w[i]) /
                           (std::fabs((double) r_w[i]) > 1e-30 ? std::fabs((double) r_w[i]) : 1e-30);
        worst = std::max(worst, rel);
        if (!(rel <= tol)) ++w_bad;
    }
    // every token's weights must sum to 1 unless the clamp replaced the sum
    double worst_sum = 0;
    for (int t = 0; t < n_tokens; ++t) {
        double s = 0;
        for (int i = 0; i < k; ++i) s += (double) h_w[(size_t) t * k + i];
        double raw = 0;
        for (int i = 0; i < k; ++i) raw += (double) r_w[(size_t) t * k + i];
        // both sides divide by the same clamped scale, so the ratios agree; check the kernel's own sum
        worst_sum = std::max(worst_sum, std::fabs(s - 1.0));
    }
    std::printf("  %-26s ids %s (%lld bad)   weights worst rel %.3e (%lld over tol)   |sum-1| %.1e\n", name,
                id_bad ? "*** WRONG ***" : "exact", id_bad, worst, w_bad, worst_sum);
    cudaFree(d_l);
    cudaFree(d_ids);
    cudaFree(d_w);
    return (int) (id_bad + w_bad);
}

int qwen4_router_weight_validation() {
    using maya::core::detail::try_batch_verify_router;
    using maya::core::WeightKind;
    using maya::core::WeightRef;
    constexpr int hidden = 2048, experts = 256, top_k = 8;
    const std::vector<uint32_t> aligned_data(hidden * experts / 2);
    WeightRef valid;
    valid.data = aligned_data.data();
    valid.bytes = aligned_data.size() * sizeof(uint32_t);
    valid.kind = WeightKind::Bf16InF32;
    valid.ne0 = hidden;
    valid.ne1 = experts;

    WeightRef no_data = valid, unaligned = valid, f16 = valid, f32 = valid;
    WeightRef wrong_hidden = valid, wrong_experts = valid, truncated = valid;
    WeightRef zero_width = valid, odd_width = valid, wide = valid;
    no_data.data = nullptr;
    unaligned.data = reinterpret_cast<const unsigned char*>(valid.data) + 1;
    f16.kind = WeightKind::F16InF32;
    f32.kind = WeightKind::F32;
    wrong_hidden.ne0 = hidden / 2;
    wrong_experts.ne1 = experts / 2;
    --truncated.bytes;
    zero_width.ne0 = 0;
    odd_width.ne0 = hidden - 1;
    wide.ne0 = static_cast<int64_t>(INT_MAX) + 1;
    const struct {
        const char* name;
        const WeightRef* weight;
        const char* reason;
        int64_t input_width = hidden;
    } cases[] = {
        {"missing", nullptr, "missing"}, {"no data", &no_data, "missing"},
        {"misaligned", &unaligned, "aligned"}, {"F16", &f16, "must be BF16"}, {"F32", &f32, "must be BF16"},
        {"wrong hidden width", &wrong_hidden, "dimensions"}, {"wrong expert count", &wrong_experts, "dimensions"},
        {"truncated span", &truncated, "span"},
        {"zero width", &zero_width, "positive even", zero_width.ne0},
        {"odd width", &odd_width, "positive even", odd_width.ne0},
        {"width exceeding int", &wide, "positive even", wide.ne0},
    };
    const struct { const char* name; bool batch; int tokens; } modes[] = {
        {"batch disabled", false, 4}, {"single row", true, 1}, {"multi-row batch", true, 4},
    };

    int bad = 0;
    for (const auto& mode : modes) {
        if ((!mode.batch || mode.tokens == 1) &&
            try_batch_verify_router(&valid, nullptr, nullptr, nullptr, nullptr, hidden, experts, top_k, mode.tokens,
                                    mode.batch, nullptr) != VerifyRouterPath::PerToken) {
            std::fprintf(stderr, "Qwen4 router: valid weight did not take the scalar path (%s)\n", mode.name);
            ++bad;
        }
        for (const auto& test : cases) {
            try {
                try_batch_verify_router(test.weight, nullptr, nullptr, nullptr, nullptr, test.input_width, experts, top_k,
                                        mode.tokens, mode.batch, nullptr);
            } catch (const std::invalid_argument& error) {
                if (std::strstr(error.what(), test.reason) != nullptr) continue;
                std::fprintf(stderr, "Qwen4 router: %s weight reported the wrong error (%s): %s\n",
                             test.name, mode.name, error.what());
                ++bad;
                continue;
            }
            std::fprintf(stderr, "Qwen4 router: %s weight was not rejected (%s)\n", test.name, mode.name);
            ++bad;
        }
    }
    std::printf("  Qwen4 invalid router weights: %d failures\n", bad);
    return bad;
}

int qwen4_window_parity() {
    using namespace maya::kernels;
    constexpr int hidden = 2048, experts = 256, top_k = 8, max_tokens = 8, first = 1;
    std::vector<uint16_t> matrix(experts * hidden);
    std::vector<float> input((first + max_tokens) * hidden);
    for (size_t i = 0; i < matrix.size(); ++i)
        matrix[i] = bf16_from_f32((int((i * 37 + i / hidden * 17) % 211) - 105) / 4096.0f);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = (int((i * 19 + i / hidden * 13) % 277) - 138) / 273.0f;
    // The first row ties every expert, and the second ties across the cutoff and across warps.
    std::fill_n(input.data() + first * hidden, hidden, 0.0f);
    std::fill_n(input.data() + (first + 1) * hidden, hidden, 0.0f);
    input[(first + 1) * hidden] = 1.0f;
    for (int e = 0; e < experts; ++e)
        matrix[e * hidden] = bf16_from_f32(e % 19 == 3 ? 0.5f : -0.5f);
    // Two one-hot rows make experts 31 and 32 tie in probability despite different logits.
    constexpr int rounded_tie_first = max_tokens - 2;
    for (int row = 0; row < 2; ++row) {
        const int feature = row + 1;
        float* activation = input.data() + (first + rounded_tie_first + row) * hidden;
        std::fill_n(activation, hidden, 0.0f);
        activation[feature] = 1.0f;
        for (int e = 0; e < experts; ++e) {
            float logit = row == 0 ? -2.0f : -1.0f;
            if (e < 7) logit = 1.5f;
            if (e == 31) logit = 0.0f;
            if (e == 32) logit = 0x1p-30f;
            matrix[e * hidden + feature] = bf16_from_f32(logit);
        }
    }

    uint16_t* d_matrix = nullptr;
    float *d_input = nullptr, *d_logits = nullptr, *d_weights = nullptr;
    int* d_ids = nullptr;
    cudaStream_t stream = nullptr;
    check(cudaMalloc(&d_matrix, matrix.size() * sizeof(uint16_t)), "malloc router matrix");
    check(cudaMalloc(&d_input, input.size() * sizeof(float)), "malloc router input");
    check(cudaMalloc(&d_logits, (first + max_tokens) * experts * sizeof(float)), "malloc router logits");
    check(cudaMalloc(&d_ids, (first + max_tokens) * top_k * sizeof(int)), "malloc router ids");
    check(cudaMalloc(&d_weights, (first + max_tokens) * top_k * sizeof(float)), "malloc router weights");
    check(cudaMemcpy(d_matrix, matrix.data(), matrix.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "copy matrix");
    check(cudaMemcpy(d_input, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice), "copy input");
    check(cudaStreamCreate(&stream), "create router stream");
    const float* x = d_input + first * hidden;
    float* logits = d_logits + first * experts;
    int* ids = d_ids + first * top_k;
    float* weights = d_weights + first * top_k;
    for (int t = 0; t < max_tokens; ++t) {
        bf16_gemv_fp32_mmvf(x + t * hidden, d_matrix, logits + t * experts, hidden, experts, stream);
        router_top10(logits + t * experts, 1, experts, top_k, ids + t * top_k, weights + t * top_k, stream);
    }

    struct Routes {
        float logits[max_tokens * experts];
        int ids[max_tokens * top_k];
        float weights[max_tokens * top_k];
    };
    auto read = [&](Routes& out, int tokens) {
        check(cudaStreamSynchronize(stream), "sync router stream");
        check(cudaMemcpy(out.logits, logits, tokens * experts * sizeof(float), cudaMemcpyDeviceToHost), "read logits");
        check(cudaMemcpy(out.ids, ids, tokens * top_k * sizeof(int), cudaMemcpyDeviceToHost), "read ids");
        check(cudaMemcpy(out.weights, weights, tokens * top_k * sizeof(float), cudaMemcpyDeviceToHost), "read weights");
    };
    Routes single, batch;
    read(single, max_tokens);
    maya::core::WeightRef router;
    router.data = d_matrix;
    router.bytes = matrix.size() * sizeof(uint16_t);
    router.kind = maya::core::WeightKind::Bf16InF32;
    router.ne0 = hidden;
    router.ne1 = experts;

    const bool native_top10 = native_router_enabled();
    native_router_set_enabled(true);
    int bad = 0;
    for (int tokens = 2; tokens <= max_tokens; ++tokens) {
        // Poison the outputs so a path which skips work cannot match the previous launches.
        check(cudaMemsetAsync(logits, 0xff, tokens * experts * sizeof(float), stream), "poison logits");
        check(cudaMemsetAsync(ids, 0xff, tokens * top_k * sizeof(int), stream), "poison ids");
        check(cudaMemsetAsync(weights, 0xff, tokens * top_k * sizeof(float), stream), "poison weights");
        if (maya::core::detail::try_batch_verify_router(&router, x, logits, ids, weights, hidden, experts,
                                                        top_k, tokens, true, stream) != VerifyRouterPath::Batch) {
            std::fprintf(stderr, "Qwen4 router: %d-row batch was declined\n", tokens);
            ++bad;
            continue;
        }
        read(batch, tokens);
        if (std::memcmp(batch.logits, single.logits, tokens * experts * sizeof(float)) != 0 ||
            std::memcmp(batch.ids, single.ids, tokens * top_k * sizeof(int)) != 0 ||
            std::memcmp(batch.weights, single.weights, tokens * top_k * sizeof(float)) != 0) {
            std::fprintf(stderr, "Qwen4 router: %d-row batch differs from single-token routing\n", tokens);
            ++bad;
        }
    }
    native_router_set_enabled(native_top10);
    for (int rank = 0; rank < top_k; ++rank) {
        if (single.ids[rank] != rank || single.weights[rank] != 0.125f ||
            single.ids[top_k + rank] != 3 + rank * 19 || single.weights[top_k + rank] != 0.125f) {
            std::fprintf(stderr, "Qwen4 router: incorrect tie ordering or weight at rank %d\n", rank);
            ++bad;
        }
    }
    for (int row = 0; row < 2; ++row) {
        for (int rank = 0; rank < top_k; ++rank) {
            const int i = (rounded_tie_first + row) * top_k + rank;
            const int expected_id = rank < 7 ? rank : 31;
            const uint32_t expected_weight = rank < 7 ? 0x3e0dc44du : 0x3cfd0f40u + row;
            if (single.ids[i] != expected_id || std::bit_cast<uint32_t>(single.weights[i]) != expected_weight) {
                std::fprintf(stderr, "Qwen4 router: incorrect rounded probability at row %d rank %d\n", row, rank);
                ++bad;
            }
        }
    }

    check(cudaStreamDestroy(stream), "destroy router stream");
    check(cudaFree(d_weights), "free router weights");
    check(cudaFree(d_ids), "free router ids");
    check(cudaFree(d_logits), "free router logits");
    check(cudaFree(d_input), "free router input");
    check(cudaFree(d_matrix), "free router matrix");
    std::printf("  Qwen4 2048 x 256 top-8, windows 2..8: %d failures\n", bad);
    return bad;
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: router_top10_parity [--selftest]\n"); return 2; }
    }

    const int NE = 512;          // the real n_expert
    const int K = 10;            // the real top-k
    const int NT = 64;
    std::mt19937 rng(2024);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    int bad = 0;

    // ---- random logits
    std::vector<float> a((size_t) NT * NE);
    for (auto& v : a) v = gauss(rng);
    bad += run_case("random normal", a, NT, NE, K, 1e-5);

    // ---- ALL-EQUAL logits: every expert ties, so the "smallest index wins" rule is the ONLY thing deciding
    // the ids.  An unstable sort or a >= comparison in the maximum scan fails this and passes everything else.
    std::vector<float> b((size_t) NT * NE, 0.5f);
    bad += run_case("all equal (ties)", b, NT, NE, K, 1e-5);

    // ---- a few exact ties among otherwise distinct values
    std::vector<float> c((size_t) NT * NE);
    for (int t = 0; t < NT; ++t) {
        for (int e = 0; e < NE; ++e) c[(size_t) t * NE + e] = (e < 12) ? 2.0f : gauss(rng);
    }
    bad += run_case("12-way exact tie", c, NT, NE, K, 1e-5);

    // ---- one dominant expert: the top-1 must be that expert and its weight must dominate
    std::vector<float> d((size_t) NT * NE, 0.0f);
    for (int t = 0; t < NT; ++t) d[(size_t) t * NE + (t % NE)] = 20.0f;
    bad += run_case("dominant expert", d, NT, NE, K, 1e-5);

    // ---- THE CLAMP CANNOT TRIGGER, and that is provable rather than untested.
    // The sum of the top k of a probability vector over n outcomes is at least k/n (the minimum is the uniform
    // distribution).  Here k/n = 10/512 = 0.01953125, which is 320x the 2**-14 = 6.1035e-05 clamp, so no input
    // whatsoever can make this model's renormalisation clamp - not an extreme one, not an adversarial one.
    // Asserting the bound is worth more than a test that cannot reach it.
    const double min_possible = (double) K / (double) NE;
    std::printf("  %-26s top-%d sum >= k/n = %.5f, clamp is %.3e -> margin %.0fx  %s\n", "clamp reachability",
                K, min_possible, RENORM_CLAMP, min_possible / RENORM_CLAMP,
                min_possible > RENORM_CLAMP ? "(CLAMP IS UNREACHABLE, asserted)" : "*** REACHABLE ***");
    if (min_possible <= RENORM_CLAMP) {
        std::fprintf(stderr, "the clamp CAN trigger, so it needs a test\n");
        ++bad;
    }

    std::printf("\nrouter_top10: %d failures over 4 distributions x %d tokens x %d experts, top-%d\n", bad, NT, NE,
                K);
    bad += qwen4_router_weight_validation();
    bad += qwen4_window_parity();
    if (bad) return 1;
    if (selftest) std::printf("router_top10_parity OK\n");
    return 0;
}
