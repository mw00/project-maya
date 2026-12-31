// gfx906 dot product of the MI50 helpers (maya::prefill::gcn) against a double product of ggml's dequantized weights
// and the q8_1 activations MMQ's quantizer writes. Random valid IQ2_S, IQ3_XXS and IQ3_S blocks; several experts of 1 to
// 197 rows in a launch at a gate/up shape and at a down shape, and one expert of 200 rows; the weight rows not a multiple
// of every tile. A row's maximum absolute difference over its maximum absolute reference, no value unwritten, no row
// outside the experts written.
#include "maya/prefill/moe_dot_gcn.hpp"
#include "maya/prefill/moe_mmq.hpp"
#include "ggml.h"
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#include "ggml-quants.h"
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

namespace gcn = maya::prefill::gcn;
namespace mq = maya::prefill::mmq;
constexpr double kLimit = 0.02;
struct Shape {
    const char* what;
    int K, w_rows;
    std::vector<int> bounds;
};
struct Verdict {
    double worst;
    size_t blocks;
};

void ck(hipError_t e) { if (e != hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(hipMalloc(&p, n)); }
    ~Dev() { hipFree(p); }
    template<class T> T* as() { return static_cast<T*>(p); }
};

void with_benign_scales(std::vector<uint8_t>& w, size_t bs, std::mt19937_64& rng) {
    for (size_t off = 0; off + bs <= w.size(); off += bs) {
        const float d = 0.05f + 4.95f * (float) (rng() >> 40) / (float) (1ull << 24);
        const uint16_t h = ggml_fp32_to_fp16(d);
        std::memcpy(w.data() + off, &h, 2);
    }
}

void dequantize(ggml_type type, const uint8_t* block, float* out, int K) {
    if (type == GGML_TYPE_IQ2_S) dequantize_row_iq2_s((const block_iq2_s*) block, out, K);
    else if (type == GGML_TYPE_IQ3_XXS) dequantize_row_iq3_xxs((const block_iq3_xxs*) block, out, K);
    else dequantize_row_iq3_s((const block_iq3_s*) block, out, K);
}

// MMQ's q8_1 for the i-quants: a column block of 128 values holds four float scales then 128 int8, and a row's blocks
// lie 144 bytes apart.
double activation(const std::vector<uint8_t>& qs, int rows, int t, int k) {
    const uint8_t* b = qs.data() + ((size_t) (k / 128) * rows + t) * 144;
    const int sub = (k % 128) / 32, i = k % 32;
    return (double) (int8_t) b[16 + 32 * sub + i] * *(const float*) (b + 4 * sub);
}

Verdict run(ggml_type type, const Shape& s, std::mt19937_64& rng) {
    const int n = (int) s.bounds.size() - 1, rows = s.bounds.back();
    const size_t bpr = s.K / ggml_blck_size(type), wb = bpr * ggml_type_size(type), bs = ggml_type_size(type);
    std::vector<std::vector<uint8_t>> w(n);
    std::vector<float> weights((size_t) n * s.w_rows * s.K);
    std::vector<std::unique_ptr<Dev>> wd;
    std::vector<gcn::Expert> ex(n);
    for (int e = 0; e < n; ++e) {
        w[e].assign((size_t) s.w_rows * wb, 0);
        for (uint8_t& byte : w[e]) byte = (uint8_t) rng();
        with_benign_scales(w[e], bs, rng);
        for (int r = 0; r < s.w_rows; ++r)
            dequantize(type, w[e].data() + r * wb, weights.data() + ((size_t) e * s.w_rows + r) * s.K, s.K);
        wd.push_back(std::make_unique<Dev>(w[e].size()));
        ck(hipMemcpy(wd.back()->p, w[e].data(), w[e].size(), hipMemcpyHostToDevice));
        ex[e] = {wd.back()->as<uint8_t>(), s.bounds[e], s.bounds[e + 1]};
    }
    std::vector<float> x((size_t) rows * s.K);
    for (float& v : x) v = (float) (rng() % 2000001) / 1000000.f - 1.f;
    Dev xd(x.size() * 4), xq(mq::q8_bytes(rows, s.K)), out((size_t) rows * s.w_rows * 4);
    ck(hipMemcpy(xd.p, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    mq::quantize(xd.as<float>(), nullptr, xq.p, type, s.K, s.K, rows, nullptr);
    std::vector<uint8_t> qs(mq::q8_bytes(rows, s.K));
    ck(hipMemcpy(qs.data(), xq.p, qs.size(), hipMemcpyDeviceToHost));
    std::vector<float> dst((size_t) rows * s.w_rows, std::nanf(""));
    ck(hipMemcpy(out.p, dst.data(), dst.size() * 4, hipMemcpyHostToDevice));
    if (!gcn::product(type, ex.data(), n, xq.p, rows, s.w_rows, s.K, out.as<float>(), s.w_rows, nullptr))
        throw std::runtime_error("the dot product refused a call it covers");
    ck(hipDeviceSynchronize());
    ck(hipMemcpy(dst.data(), out.p, dst.size() * 4, hipMemcpyDeviceToHost));
    Verdict v{0, 0};
    int unwritten = 0, touched = 0;
    for (int e = 0; e < n; ++e) {
        v.blocks += (size_t) s.w_rows * bpr;
        for (int t = s.bounds[e]; t < s.bounds[e + 1]; ++t) {
            double md = 0, mr = 0;
            for (int c = 0; c < s.w_rows; ++c) {
                const float* dw = weights.data() + ((size_t) e * s.w_rows + c) * s.K;
                double acc = 0;
                for (int k = 0; k < s.K; ++k) acc += activation(qs, rows, t, k) * dw[k];
                md = std::max(md, std::fabs((double) dst[(size_t) t * s.w_rows + c] - acc));
                mr = std::max(mr, std::fabs(acc));
                unwritten += std::isnan(dst[(size_t) t * s.w_rows + c]) ? 1 : 0;
            }
            v.worst = std::max(v.worst, md / std::max(mr, 1e-30));
        }
    }
    for (int t = 0; t < rows; ++t) {
        bool taken = false;
        for (int e = 0; e < n; ++e) taken |= t >= s.bounds[e] && t < s.bounds[e + 1];
        if (!taken && !std::isnan(dst[(size_t) t * s.w_rows])) ++touched;
    }
    if (unwritten || touched)
        throw std::runtime_error(std::to_string(unwritten) + " values unwritten, " + std::to_string(touched) +
                                 " rows outside the experts written (" + ggml_type_name(type) + ", " + s.what + ")");
    std::cout << "  " << ggml_type_name(type) << ", " << s.what << " (K " << s.K << ", " << s.w_rows << " weight rows, " << n
              << " experts, " << rows << " rows): |difference| / |reference| at most " << v.worst << '\n';
    return v;
}

int main() {
    try {
        setenv("MAYA_GLM_PF_DOT", "1", 1);
        ck(hipSetDevice(0));
        hipDeviceProp_t pr{};
        ck(hipGetDeviceProperties(&pr, 0));
        if (!gcn::supported(GGML_TYPE_IQ2_S)) {
            std::cout << "SKIP: the dot product is gfx906's (this device: " << pr.gcnArchName << ")\n";
            return 77;
        }
        std::mt19937_64 rng(0x243f6a8885a308d3ull);
        const Shape shapes[] = {{"gate/up", 4096, 384, {0, 1, 5, 13, 29, 61, 100, 197}},
                                {"down", 2048, 640, {0, 3, 9, 17, 33, 70}},
                                {"one expert of 200 rows", 4096, 128, {0, 200}}};
        double worst = 0;
        size_t blocks = 0;
        for (ggml_type t : {GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S})
            for (const Shape& s : shapes) {
                const Verdict v = run(t, s, rng);
                worst = std::max(worst, v.worst);
                blocks += v.blocks;
            }
        if (worst > kLimit) throw std::runtime_error("the dot product differs from the reference by " + std::to_string(worst));
        std::cout << "PASS: " << blocks << " random blocks a type, the worst row |difference| / |reference| " << worst << " (the limit "
                  << kLimit << "), no value unwritten, no row outside the experts written\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
