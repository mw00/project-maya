#include "nc_exl3.h"
#include "nc_gguf.h"
#include "nc_quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    const bool use_hip = argc == 2 && std::strcmp(argv[1], "--hip") == 0;
    constexpr int k = 128, n = 256, k2 = 8;
    // Shard tensors need not be naturally aligned. Compare reconstructed rows
    // against the batched CPU path, including a permutation that crosses bands.
    std::vector<uint8_t> words(k * n / 2 + 1), su(2 * k + 1), sv(2 * n + 1);
    uint32_t rng = 13;
    for (auto & v : words) {
        rng = 1664525u * rng + 1013904223u;
        v = (uint8_t) (rng >> 24);
    }
    auto fill_scales = [](std::vector<uint8_t> & scales, int count) {
        for (int i = 0; i < count; ++i) {
            const uint16_t bits = nc::fp32_to_fp16(0.5f + (float) i / (2 * count));
            std::memcpy(scales.data() + 1 + 2 * i, &bits, sizeof(bits));
        }
    };
    fill_scales(su, k);
    fill_scales(sv, n);
    const nc::exl3_mat m{reinterpret_cast<const uint32_t *>(words.data() + 1),
                         reinterpret_cast<const uint16_t *>(su.data() + 1),
                         reinterpret_cast<const uint16_t *>(sv.data() + 1), k, n, k2, 2, n / 16};
    std::vector<float> x(k), y(n), row(k);
    std::vector<int32_t> perm(n);
    for (int i = 0; i < k; ++i) { x[i] = std::sin((float) i) * 0.1f; }
    for (int i = 0; i < n; ++i) { perm[i] = (i + 17) % n; }
    nc::thread_pool tp(2);
    nc::exl3_matmul(m, perm.data(), x.data(), k, 1, y.data(), n, tp);
    double error = 0, reference = 0;
    for (int r = 0; r < n; ++r) {
        nc::exl3_decode_row(m, r, row.data());
        double dot = 0;
        for (int i = 0; i < k; ++i) { dot += (double) x[i] * row[i]; }
        const double delta = dot - y[perm[r]];
        error += delta * delta;
        reference += dot * dot;
    }
    // The matmul path rounds rotated input activations to FP16.
    const double rms = std::sqrt(error / reference);
    std::printf("EXL3 reconstructed rows versus permuted matmul, relative RMS %.6g\n", rms);
    if (!(rms < 0.002)) { return 1; }
    if (!use_hip) { return 0; }
#if defined(NC_WITH_HIP)
    // Force streaming by setting the cache limit to zero. Cross the GPU batch
    // boundary and validate both the output permutation and padded row strides.
    auto gpu = nc::make_exl3_hip_device(0, 0, 0);
    constexpr int batch = 75, xs = k + 5, ys = n + 7;
    std::vector<float> xb(batch * xs), cb(batch * ys, -1.0f), gb(batch * ys, -1.0f);
    for (int i = 0; i < batch * xs; ++i) { xb[i] = std::sin((float) i * 0.19f) * 0.1f; }
    nc::exl3_matmul(m, perm.data(), xb.data(), xs, batch, cb.data(), ys, tp);
    gpu->matmul(m, perm.data(), xb.data(), xs, batch, gb.data(), ys);
    const uint64_t one_weight_bytes = gpu->bytes();
    const nc::exl3_mat other = m;
    gpu->matmul(other, perm.data(), xb.data(), xs, batch, gb.data(), ys);
    if (gpu->bytes() != one_weight_bytes) { return 1; }
    gpu->matmul(m, perm.data(), xb.data(), xs, batch, gb.data(), ys);
    error = 0;
    reference = 0;
    for (int t = 0; t < batch; ++t) {
        for (int j = 0; j < n; ++j) {
            const float ref = cb[t * ys + j];
            const float got = gb[t * ys + j];
            if (!std::isfinite(got)) { return 1; }
            error += (double) (got - ref) * (got - ref);
            reference += (double) ref * ref;
        }
        for (int j = n; j < ys; ++j) { if (gb[t * ys + j] != -1.0f) { return 1; } }
    }
    const double gpu_rms = std::sqrt(error / reference);
    std::printf("EXL3 HIP versus CPU batched projection, relative RMS %.6g\n", gpu_rms);
    if (!(gpu_rms < 0.002)) { return 1; }
    auto grouped = nc::make_exl3_hip_device(0, 0, 64u << 20);
    std::vector<float> p0(3 * ys), p1(3 * ys), q0(3 * ys), q1(3 * ys);
    const nc::exl3_projection projections[] = {{&m, perm.data(), p0.data(), ys}, {&other, nullptr, p1.data(), ys}};
    if (!grouped->project(projections, 2, xb.data(), xs, 3)) { return 1; }
    grouped->matmul(m, perm.data(), xb.data(), xs, 3, q0.data(), ys);
    grouped->matmul(other, nullptr, xb.data(), xs, 3, q1.data(), ys);
    for (int t = 0; t < 3; ++t) {
        for (int j = 0; j < n; ++j) {
            if (!(std::fabs(p0[t * ys + j] - q0[t * ys + j]) < 0.0001f) ||
                !(std::fabs(p1[t * ys + j] - q1[t * ys + j]) < 0.0001f)) { return 1; }
        }
    }
    // Use distinct expert weights and routes, with both a full tile and a tail.
    std::vector<uint8_t> second = words;
    for (auto & b : second) { b ^= 0xa5; }
    nc::exl3_mat up[3] = {m, m, m};
    up[1].trellis = reinterpret_cast<const uint32_t *>(second.data() + 1);
    nc::exl3_mat down[3] = {
        {up[1].trellis, m.svh, m.suh, n, k, k2, 2, k / 16},
        {m.trellis, m.svh, m.suh, n, k, k2, 2, k / 16},
        {m.trellis, m.svh, m.suh, n, k, k2, 2, k / 16}
    };
    constexpr int topk = 2;
    std::vector<float> latent(batch * k), weights(batch * topk), ref(batch * k, 0), got(batch * k);
    std::vector<int32_t> ids(batch * topk);
    for (int t = 0; t < batch; ++t) {
        std::memcpy(latent.data() + t * k, xb.data() + t * xs, k * sizeof(float));
        ids[t * topk] = t % 7 == 0 ? 2 : 1;
        ids[t * topk + 1] = 0;
        weights[t * topk] = 0.23f;
        weights[t * topk + 1] = 0.77f;
        for (int j = topk - 1; j >= 0; --j) {
            float h[n], y[k];
            const int expert = ids[t * topk + j];
            nc::exl3_matmul(up[expert], nullptr, latent.data() + t * k, k, 1, h, n, tp);
            for (float & v : h) {
                const float a = std::fmax(16.0f * std::tanh(v / 16.0f), 0.0f);
                v = a * a;
            }
            nc::exl3_matmul(down[expert], nullptr, h, n, 1, y, k, tp);
            for (int c = 0; c < k; ++c) { ref[t * k + c] += weights[t * topk + j] * y[c]; }
        }
    }
    if (!grouped->routed(up, down, 3, latent.data(), batch, topk, ids.data(), weights.data(), got.data())) { return 1; }
    error = 0;
    reference = 0;
    for (int i = 0; i < batch * k; ++i) {
        if (!std::isfinite(got[i])) { return 1; }
        const double delta = got[i] - ref[i];
        error += delta * delta;
        reference += (double) ref[i] * ref[i];
    }
    const double routed_rms = std::sqrt(error / reference);
    std::printf("EXL3 HIP versus CPU grouped experts, relative RMS %.6g\n", routed_rms);
    return routed_rms < 0.003 ? 0 : 1;
#else
    std::fprintf(stderr, "EXL3 test was built without HIP\n");
    return 1;
#endif
}
