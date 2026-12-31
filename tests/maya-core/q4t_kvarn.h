// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
//
// Scalar oracle for device codecs. VarN follows arXiv:2606.03458, Algorithm 1.
// Input K (after RoPE) or V in token-major order. Decode returns the original basis.
#pragma once

#include "q4_kvarn.h"
#include "q4_quant.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace q4::kvarn::reference {

using axis = std::array<float, width>;
using matrix = std::array<float, elements>;

inline void hadamard(float * x) {
    for (int stride = 1; stride < width; stride *= 2) {
        for (int base = 0; base < width; base += 2 * stride) {
            for (int i = base; i < base + stride; ++i) {
                const float a = x[i], b = x[i + stride];
                x[i] = a + b;
                x[i + stride] = a - b;
            }
        }
    }
    for (int i = 0; i < width; ++i) {
        x[i] *= inv_sqrt_width;
    }
}

inline axis variances(const matrix & x, bool columns) {
    axis v;
    for (int i = 0; i < width; ++i) {
        double sum = 0, squares = 0;
        for (int j = 0; j < width; ++j) {
            const double a = x[columns ? j * width + i : i * width + j];
            sum += a;
            squares += a * a;
        }
        v[i] = (float) std::max(0.0, (squares - sum * sum / width) / width);
    }
    return v;
}

inline float imbalance(const axis & v) {
    const auto range = std::minmax_element(v.begin(), v.end());
    return *range.second / std::max(*range.first, 1.e-8f);
}

inline void update(axis & scale, const axis & variance) {
    for (int i = 0; i < width; ++i) {
        const float log_step = 0.5f * std::log(std::clamp(variance[i], 1.e-8f, 1.e12f));
        scale[i] = std::exp(std::clamp(std::log(scale[i]) + log_step, -0.3f, 10.f));
    }
}

inline axis fit(const matrix & source, int passes) {
    axis rows, cols;
    rows.fill(1.f);
    cols.fill(1.f);
    matrix x = source;
    auto normalize = [&]() {
        for (int i = 0; i < elements; ++i) {
            x[i] = source[i] / cols[i % width] / rows[i / width];
        }
    };
    axis best = cols;
    axis vc = variances(x, true);
    float lowest = imbalance(vc) + imbalance(variances(x, false));
    for (int n = 0; n < passes; ++n) {
        update(cols, vc);
        normalize();
        update(rows, variances(x, false));
        normalize();
        vc = variances(x, true);
        const float score = imbalance(vc) + imbalance(variances(x, false));
        if (score <= lowest) {
            lowest = score;
            best = cols;
        }
    }
    // Quantizing each normalized row by its own range and then folding its
    // positive scale into minimum and step cancels that scale algebraically.
    return best;
}

inline float put_half(uint8_t * p, float x) {
    const uint16_t h = fp32_to_fp16(x);
    p[0] = (uint8_t) h;
    p[1] = (uint8_t) (h >> 8);
    return fp16_to_fp32(h);
}

inline float get_half(const uint8_t * p) {
    return fp16_to_fp32((uint16_t) (p[0] | (p[1] << 8)));
}

inline bool encode(const matrix & input, int bits, int passes, uint8_t * tile, size_t capacity) {
    if (!tile || !tile_bytes(bits) || capacity < (size_t) tile_bytes(bits) || (passes != 8 && passes != 16)) {
        return false;
    }
    matrix x = input;
    for (float a : x) {
        if (!std::isfinite(a) || std::abs(a) > 65504.f) {
            return false;
        }
    }
    for (int i = 0; i < elements; i += width) {
        hadamard(&x[i]);
    }

    axis cols = fit(x, passes);
    for (int c = 0; c < width; ++c) {
        // Keep the affine metadata finite even for coherent near-max FP16 inputs.
        for (int i = c; i < elements; i += width) {
            cols[c] = std::max(cols[c], std::abs(x[i]) / 32768.f);
        }
        cols[c] = put_half(tile + channel_offset + 2 * c, cols[c]);
    }
    std::memset(tile + codes_offset, 0, tile_bytes(bits) - codes_offset);
    const int levels = (1 << bits) - 1;
    for (int r = 0; r < width; ++r) {
        float * row = &x[r * width];
        for (int c = 0; c < width; ++c) {
            row[c] /= cols[c];
        }
        const auto range = std::minmax_element(row, row + width);
        const float lo = *range.first, span = *range.second - lo;
        const float step = span > 0 ? std::max(span / levels, 0x1p-24f) : 0.f;
        put_half(tile + minimum_offset + 2 * r, lo);
        put_half(tile + step_offset + 2 * r, step);
        for (int c = 0; c < width; ++c) {
            const int code = step > 0 ? std::clamp((int) std::round((row[c] - lo) / step), 0, levels) : 0;
            for (int p = 0; p < bits; ++p) {
                tile[plane_offset(bits, r, p) + c / 8] |= (uint8_t) (((code >> p) & 1) << (c % 8));
            }
        }
    }
    return true;
}

inline bool decode(const uint8_t * tile, size_t capacity, int bits, matrix & out) {
    if (!tile || !tile_bytes(bits) || capacity < (size_t) tile_bytes(bits)) {
        return false;
    }
    for (int r = 0; r < width; ++r) {
        const float minimum = get_half(tile + minimum_offset + 2 * r);
        const float step = get_half(tile + step_offset + 2 * r);
        for (int c = 0; c < width; ++c) {
            const float channel = get_half(tile + channel_offset + 2 * c);
            out[r * width + c] = reconstruct(read_code(tile, bits, r, c), channel, minimum, step);
        }
        hadamard(&out[r * width]);
    }
    return true;
}

}  // namespace q4::kvarn::reference
