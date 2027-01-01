// Spec: docs/maya-core/spec/gguf-quant-blocks.md
// Project Maya - qwen4moe
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if (defined(__CUDACC__) || defined(__HIP__)) && !defined(Q4_GPU_EMU) && !defined(SYCL_LANGUAGE_VERSION)
#include "q4_gpu.h"
#include "../q4_kvarn.h"

namespace q4::kvarn {

constexpr int seal_threads = 512;
constexpr int seal_lds_bytes = (2 * (seal_threads / 32) + 5) * width * sizeof(float) + 16;
static_assert(seal_lds_bytes <= Q4_LDS_MAX);

namespace detail {

Q4_DEV float variance(float sum, float squares) {
    return fmaxf(0.f, (squares - sum * sum / width) / width);
}

// Half a log-variance step with the same clamp as the CPU oracle.
Q4_DEV float adjust(float scale, float var) {
    const float x = logf(scale) + 0.5f * logf(fminf(1.e12f, fmaxf(1.e-8f, var)));
    return expf(fminf(10.f, fmaxf(-0.3f, x)));
}

Q4_DEV float ratio(const q4_item & it, const float * values) {
    const int lane = it.tid() % 32;
    float lo = values[lane], hi = lo;
    Q4_UNROLL
    for (int j = 32; j < width; j += 32) {
        const float v = values[lane + j];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    Q4_UNROLL
    for (int s = 1; s < 32; s *= 2) {
        lo = fminf(lo, q4_shfl_xor(it, lo, s));
        hi = fmaxf(hi, q4_shfl_xor(it, hi, s));
    }
    return hi / fmaxf(lo, 1.e-8f);
}

}  // namespace detail

// One 512-thread block per aligned 128-token slice. Input starts at the
// first row (stride in FP16 elements). Output must be 4-byte aligned.
// Each logical group of 32 lanes owns eight rows throughout the fit.
// The transformed tile stays in registers. Only partial moments cross groups.
Q4_DEV void seal(const q4_item & it, unsigned char * lds, const uint16_t * input, int stride,
                 uint8_t * tile, int bits, int passes) {
    const int t = it.tid(), lane = t % 32, group = t / 32;
    constexpr int groups = seal_threads / 32;
    constexpr int nr = width / groups;
    unsigned char * lds_base = lds;
    auto * sums = q4_lds_take<float[width]>(lds, groups);
    auto * squares = q4_lds_take<float[width]>(lds, groups);
    float * cols = q4_lds_take<float>(lds, width);
    float * best = q4_lds_take<float>(lds, width);
    float * vc = q4_lds_take<float>(lds, width);
    float * vr = q4_lds_take<float>(lds, width);
    float * origin = q4_lds_take<float>(lds, width);
    int & improve = *q4_lds_take<int>(lds, 1);
    float x[nr][4], rows[nr];
    float lowest = 0.f;

    Q4_UNROLL
    for (int i = 0; i < nr; ++i) {
        rows[i] = 1.f;
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            float a = q4_f16_to_f32(input[(group * nr + i) * stride + j * 32 + lane]);
            Q4_UNROLL
            for (int s = 1; s < 32; s *= 2) {
                const float peer = q4_shfl_xor(it, a, s);
                a = lane & s ? peer - a : a + peer;
            }
            x[i][j] = a;
        }
        const float a = x[i][0] + x[i][1], b = x[i][0] - x[i][1];
        const float c = x[i][2] + x[i][3], d = x[i][2] - x[i][3];
        x[i][0] = (a + c) * inv_sqrt_width;
        x[i][1] = (b + d) * inv_sqrt_width;
        x[i][2] = (a - c) * inv_sqrt_width;
        x[i][3] = (b - d) * inv_sqrt_width;
    }
    if (t < width) cols[t] = 1.f;
    // Center the column moments to limit cancellation for repeated rows.
    // Start at the first observation, then use the previous column mean.
    if (!group) {
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) origin[32 * j + lane] = x[0][j];
    }
    q4_sync(it);

    for (int n = 0; n <= passes; ++n) {
        float inv[4];
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) inv[j] = 1.f / cols[j * 32 + lane];
        float sum[4] = {}, sq[4] = {};
        Q4_UNROLL
        for (int i = 0; i < nr; ++i) {
            float a = 0.f, b = 0.f;
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const float v = x[i][j] * inv[j];
                a += v;
                b = fmaf(v, v, b);
            }
            Q4_UNROLL
            for (int s = 1; s < 32; s *= 2) {
                a += q4_shfl_xor(it, a, s);
                b += q4_shfl_xor(it, b, s);
            }
            const float var = detail::variance(a, b);
            if (n) rows[i] = detail::adjust(rows[i], var / (rows[i] * rows[i]));
            const float r = 1.f / rows[i];
            if (!lane) vr[group * nr + i] = var * r * r;
            Q4_UNROLL
            for (int j = 0; j < 4; ++j) {
                const float v = x[i][j] * inv[j] * r - origin[32 * j + lane] * inv[j];
                sum[j] += v;
                sq[j] = fmaf(v, v, sq[j]);
            }
        }
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            sums[group][32 * j + lane] = sum[j];
            squares[group][32 * j + lane] = sq[j];
        }
        q4_sync(it);
        if (t < width) {
            float a = 0.f, b = 0.f;
            Q4_UNROLL
            for (int g = 0; g < groups; ++g) {
                a += sums[g][t];
                b += squares[g][t];
            }
            vc[t] = detail::variance(a, b);
            origin[t] += a * (cols[t] / width);
        }
        q4_sync(it);
        // Both 32-lane halves participate on wave64 devices.
        if (t < Q4_WARP) {
            const float score = detail::ratio(it, vc) + detail::ratio(it, vr);
            // Prefer the later fit when scores tie within FP32 reduction noise.
            if (!t) improve = !n || score <= lowest * (1.f + 8.f * 0x1p-23f);
            lowest = !n ? score : fminf(lowest, score);
        }
        q4_sync(it);
        if (t < width) {
            if (improve) best[t] = cols[t];
            cols[t] = detail::adjust(cols[t], vc[t]);
        }
        q4_sync(it);
    }

    Q4_UNROLL
    for (int j = 0; j < 4; ++j) {
        float peak = 0.f;
        Q4_UNROLL
        for (int i = 0; i < nr; ++i) peak = fmaxf(peak, fabsf(x[i][j]));
        sums[group][32 * j + lane] = peak;
    }
    q4_sync(it);
    uint16_t scale_h = 0;
    if (t < width) {
        float scale = best[t];
        Q4_UNROLL
        for (int g = 0; g < groups; ++g) scale = fmaxf(scale, sums[g][t] / 32768.f);
        scale_h = q4_f32_to_f16(scale);
        cols[t] = q4_f16_to_f32(scale_h);
    }
    q4_sync(it);
    float col[4];
    Q4_UNROLL
    for (int j = 0; j < 4; ++j) col[j] = cols[32 * j + lane];
    q4_sync(it);
    static_assert(768 + width * 16 * 8 <= seal_lds_bytes, "seal LDS staging buffer must fit bits<=8");
    uint8_t * stage = lds_base;
    auto * meta = reinterpret_cast<uint16_t *>(stage);
    if (t < width) meta[t] = scale_h;
    const int levels = (1 << bits) - 1;
    Q4_UNROLL
    for (int i = 0; i < nr; ++i) {
        const int row = group * nr + i;
        float lo = 65504.f, hi = -65504.f;
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            x[i][j] /= col[j];
            lo = fminf(lo, x[i][j]);
            hi = fmaxf(hi, x[i][j]);
        }
        Q4_UNROLL
        for (int s = 1; s < 32; s *= 2) {
            lo = fminf(lo, q4_shfl_xor(it, lo, s));
            hi = fmaxf(hi, q4_shfl_xor(it, hi, s));
        }
        const float step = hi > lo ? fmaxf((hi - lo) / levels, 0x1p-24f) : 0.f;
        if (!lane) {
            meta[minimum_offset / 2 + row] = q4_f32_to_f16(lo);
            meta[step_offset / 2 + row] = q4_f32_to_f16(step);
        }
        Q4_UNROLL
        for (int j = 0; j < 4; ++j) {
            const float scaled = step > 0.f ? (x[i][j] - lo) / step : 0.f;
            const int code = q4_min(levels, q4_max(0, int(roundf(fminf(float(levels), fmaxf(0.f, scaled))))));
            for (int p = 0; p < bits; ++p) {
                const auto mask = q4_ballot(it, (code >> p) & 1);
                if (!lane) {
                    auto * words = reinterpret_cast<uint32_t *>(stage + plane_offset(bits, row, p));
                    words[j] = uint32_t(mask >> (q4_lane(it) & 32));
                }
            }
        }
    }
    q4_sync(it);
    const int nwords = tile_bytes(bits) / 4;
    const auto * src32 = reinterpret_cast<const uint32_t *>(stage);
    auto * dst32 = reinterpret_cast<uint32_t *>(tile);
    for (int w = t; w < nwords; w += seal_threads) dst32[w] = src32[w];
}

}  // namespace q4::kvarn
#endif
