// Intel SYCL, the few-queries path after unpack_sel_kernel. One work-group per head.
// Compute the 64-row tiles' maxima independently. Keep the reference kernel's
// 32-lane dot and sum trees and its sequential updates of the denominator and output.
#pragma once

#include "ds4_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sycl/sycl.hpp>

namespace maya::ds4::sycl_sparse {

constexpr int kWidth = 512, kTile = 64, kWindow = 128, kSelected = 4096;
constexpr int kMaxTiles = (kWindow + kSelected + kTile - 1) / kTile;

inline bool supported(const sycl::device& dev) {
    const auto sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
    return std::find(sizes.begin(), sizes.end(), 32) != sizes.end() &&
           dev.get_info<sycl::info::device::max_work_group_size>() >= kWidth &&
           dev.get_info<sycl::info::device::local_mem_size>() >= kMaxTiles * (kTile + 3) * sizeof(float);
}

inline bool enabled() {
    static const bool on = [] {
        const char* p = std::getenv("MAYA_DS4_SYCL_SPARSE");
        return p && std::atoi(p) == 1 && !maya::sycl_compat::multi_device() &&
               supported(maya::sycl_compat::default_queue().get_device());
    }();
    return on;
}

inline bool fits(int T, int heads, int d, const AttnRows& a, int stride, const Finish* fin) {
    return T == 1 && !a.gen && heads == 64 && d == kWidth && !fin && a.win0[0] >= 0 &&
           a.nwin[0] > 0 && a.nwin[0] <= kWindow && a.nsel[0] >= 0 && a.nsel[0] <= stride &&
           a.nsel[0] <= kSelected;
}

inline float reduce32(sycl::sub_group sg, float a) {
#pragma unroll
    for (int q = 16; q > 0; q >>= 1) a += sycl::permute_group_by_xor(sg, a, q);
    return a;
}
inline float maximum(sycl::sub_group sg, float a) {
#pragma unroll
    for (int q = 16; q > 0; q >>= 1) a = fmaxf(a, sycl::permute_group_by_xor(sg, a, q));
    return a;
}
inline float bf(uint16_t bits) { return sycl::bit_cast<float>(uint32_t(bits) << 16); }
using Query16 = float __attribute__((ext_vector_type(16)));
using Bits16 = uint16_t __attribute__((ext_vector_type(16)));
inline void attn(const float* q, const uint16_t* ring, const uint16_t* keys, int win, int sel, const float* sink,
                 int heads, float scale, float* out, cudaStream_t st) {
    auto& queue = ::maya::sycl_compat::queue_of(st);
    const int n = win + sel, nt = (n + kTile - 1) / kTile, cap = nt * kTile;
    constexpr int D = kWidth, W = kWidth, NS = W / 32;
    queue.submit([&](sycl::handler& cgh) {
        // Work-group storage holds scores (later probabilities), per-tile maxima,
        // old-output rescaling factors, and tile sums. At most 4422 floats.
        sycl::local_accessor<float, 1> scores(cap, cgh), maxima(nt, cgh), scales(nt, cgh), sums(nt, cgh);
        cgh.parallel_for(sycl::nd_range<1>(heads * W, W), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
            const auto sg = it.get_sub_group();
            const int h = it.get_group(0), tid = it.get_local_linear_id();
            const int wp = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
            Query16 v;
            std::memcpy(&v, q + h * D + lane * 16, sizeof(v));
#pragma unroll 2
            for (int j = wp; j < n; j += NS) {
                const uint16_t* row = j < win ? ring + D * j : keys + D * (j - win);
                Bits16 x;
                std::memcpy(&x, row + lane * 16, sizeof(x));
                float s = 0.f;
#pragma unroll
                for (int i = 0; i < 16; i++) s += v[i] * bf(x[i]);
                s = reduce32(sg, s);
                if (lane == 0) scores[j] = s * scale;
            }
            sycl::group_barrier(it.get_group());
            for (int i = wp; i < nt; i += NS) {
                const int j = i * kTile + lane;
                float peak = -INFINITY;
                if (j < n) peak = fmaxf(peak, scores[j]);
                if (j + 32 < n) peak = fmaxf(peak, scores[j + 32]);
                peak = maximum(sg, peak);
                if (!lane) maxima[i] = peak;
            }
            sycl::group_barrier(it.get_group());
            // The previous maximum depends only on complete preceding tiles. The
            // denominator and result below still iterate over the tiles in order.
            for (int i = wp; i < nt; i += NS) {
                float old = -1.e30f;
                for (int u = 0; u < i; u++) old = fmaxf(old, maxima[u]);
                float peak = fmaxf(old, maxima[i]), sum = 0;
                const int j = i * kTile + lane;
#pragma unroll
                for (int t = 0; t < 2; t++)
                    if (j + t * 32 < n) {
                        const float p = expf(scores[j + t * 32] - peak);
                        scores[j + t * 32] = p;
                        sum += p;
                    }
                sum = reduce32(sg, sum);
                if (!lane) {
                    scales[i] = expf(old - peak);
                    sums[i] = sum;
                }
            }
            sycl::group_barrier(it.get_group());
            float value = 0.f, den = 0.f, peak = -1.e30f;
            for (int i = 0; i < nt; i++) {
                const float sc = scales[i];
                peak = fmaxf(peak, maxima[i]);
                den = den * sc + sums[i];
                value *= sc;
                const int hi = sycl::min(n, kTile * (i + 1));
                const int left = i * kTile;
                const int mid = sycl::min(hi, sycl::max(left, win));
                // Split at the window boundary. Both spans stay in the original row
                // order, with one FP32 rounding per multiply and add.
                auto span = [&](const uint16_t* base, int start, int end, int shift) {
#pragma unroll 16
                    for (int j = start; j < end; ++j) value += scores[j] * bf(base[D * (j - shift) + tid]);
                };
                span(ring, left, mid, 0);
                span(keys, mid, hi, win);
            }
            den += expf(sink[h] - peak);
            out[h * D + tid] = value / den;
        });
    });
}
}  // namespace maya::ds4::sycl_sparse
