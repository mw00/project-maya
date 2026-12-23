#include "nc_exl3.h"
#include "nc_gguf.h"
#include "nc_quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

int main() {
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
    return rms < 0.002 ? 0 : 1;
}
