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
    constexpr int batch = 19, xs = k + 5, ys = n + 7;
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
    return gpu_rms < 0.002 ? 0 : 1;
#else
    std::fprintf(stderr, "EXL3 test was built without HIP\n");
    return 1;
#endif
}
