// SPDX-License-Identifier: Apache-2.0
// Spec: docs/maya-core/spec/test-runner.md
// Project Maya - qwen4moe
//
// Exercise the real CUDA multi-projection dispatcher directly, including the paths normally
// bypassed by the DP4A shortcut. A compute_61 PTX-only build also exercises the fallback on
// newer devices. Each launch starts with a fresh sentinel, including the generic reference.
#include "q4k_dec_mm.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <vector>

namespace {

template <class T> struct device_buffer {
    T * ptr = nullptr;

    explicit device_buffer(size_t n) { Q4G_CHECK(cudaMalloc(&ptr, n * sizeof(T))); }
    ~device_buffer() { (void) cudaFree(ptr); }
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
};

struct shape {
    const char * name;
    int          tokens, width, rows;
    bool         mixed, split_k;
};

// Built for the same targets as q4_gpu. Record which device pass survived image selection,
// even when the driver compiled older PTX for a newer GPU.
__global__ void image_arch(int * out) {
#if defined(__CUDA_ARCH__)
    *out = __CUDA_ARCH__ / 10;
#endif
}

void report_image() {
    device_buffer<int> d(1);
    image_arch<<<1, 1>>>(d.ptr);
    Q4G_CHECK(cudaGetLastError());
    int arch = 0;
    Q4G_CHECK(cudaMemcpy(&arch, d.ptr, sizeof(arch), cudaMemcpyDeviceToHost));
    int dev = 0;
    cudaDeviceProp prop{};
    cudaFuncAttributes attr{};
    Q4G_CHECK(cudaGetDevice(&dev));
    Q4G_CHECK(cudaGetDeviceProperties(&prop, dev));
    Q4G_CHECK(cudaFuncGetAttributes(&attr, image_arch));
    std::printf("device %d, compute %d, binary %d, PTX %d\n", 10 * prop.major + prop.minor, arch,
                attr.binaryVersion, attr.ptxVersion);
}

bool check_case(const shape & c) {
    const int    k = c.width, n = c.rows;
    const size_t elements = (size_t) n * c.tokens;
    const size_t stride   = (size_t) q4_i8g128_row_bytes(k);
    const size_t first    = c.mixed ? (size_t) k * sizeof(uint16_t) : stride;
    std::vector<float> x((size_t) k * c.tokens);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = (float) (1 + i % 13) / 16.0f;
    }
    std::vector<uint8_t> weights((first + stride) * n);
    for (int j = 0; j < 2; ++j) {
        for (int r = 0; r < n; ++r) {
            uint8_t * row = weights.data() + (j == 0 ? first * r : first * n + stride * r);
            if (j == 0 && c.mixed) {
                for (int i = 0; i < k; ++i) {
                    const uint16_t bf = (uint16_t) (0x3f00 + (i + r) % 32);
                    std::memcpy(row + 2 * i, &bf, sizeof(bf));
                }
            } else {
                for (int i = 0; i < k; ++i) {
                    row[i] = (uint8_t) (1 + (i + r + j) % 7);
                }
                for (int g = 0; g < k / 128; ++g) {
                    const float scale = (float) (1 + (g + r + j) % 3) / 16.0f;
                    std::memcpy(row + k + g * sizeof(float), &scale, sizeof(scale));
                }
            }
        }
    }
    device_buffer<float>   dx(x.size()), dy(2 * elements);
    device_buffer<uint8_t> dw(weights.size());
    Q4G_CHECK(cudaMemcpy(dx.ptr, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    Q4G_CHECK(cudaMemcpy(dw.ptr, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    q4a_mm a[2]{};
    for (int j = 0; j < 2; ++j) {
        a[j].w.data      = dw.ptr + (j == 0 ? 0 : first * n);
        a[j].w.type      = j == 0 && c.mixed ? q4::T_BF16 : q4::T_I8G128;
        a[j].w.n_in      = k;
        a[j].w.n_out     = n;
        a[j].w.row_bytes = j == 0 ? first : stride;
        a[j].x           = dx.ptr;
        a[j].ldx         = k;
        a[j].y           = dy.ptr + j * elements;
        a[j].ldy         = n;
        a[j].T           = c.tokens;
    }
    const int rt = 2 * ((n + 7) / 8);
    device_buffer<float>    parts((size_t) rt * 8 * 16 * c.tokens);
    device_buffer<uint32_t> done(rt);
    Q4G_CHECK(cudaMemset(done.ptr, 0, rt * sizeof(uint32_t)));
    auto run = [&](int units) {
        std::vector<float> out(2 * elements);
        const size_t bytes = out.size() * sizeof(float);
        Q4G_CHECK(cudaMemset(dy.ptr, 0xff, bytes));  // NaN, even if both launches silently do nothing
        q4g_dec_mixed_v2_multi(nullptr, a, 2, units, c.split_k ? parts.ptr : nullptr,
                               c.split_k ? done.ptr : nullptr, c.split_k ? rt : 0);
        Q4G_CHECK(cudaMemcpy(out.data(), dy.ptr, bytes, cudaMemcpyDeviceToHost));
        return out;
    };
    // n_cu=0 forces the generic kernel. At 30 units the same shapes retain NT=256 and the
    // same G32 and reduction order, while entering each specialised branch on capable images.
    const auto ref = run(0);
    const auto got = run(30);
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i]) || ref[i] <= 0.0f || got[i] != ref[i]) {
            std::fprintf(stderr, "%s: projection %zu token %zu row %zu: generic %g, dispatch %g\n",
                         c.name, i / elements, i % elements / n, i % n, (double) ref[i], (double) got[i]);
            return false;
        }
    }
    std::printf("%s: all %zu values match\n", c.name, got.size());
    return true;
}

}  // namespace

int main() {
    try {
        int count = 0;
        const cudaError_t status = cudaGetDeviceCount(&count);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !count)) {
            std::fprintf(stderr, "CUDA device unavailable\n");
            return 77;
        }
        Q4G_CHECK(status);
        report_image();
        const shape cases[] = {
            {"mixed MR2", 2, 2048, 1024, true, false},  // 128 + 64 blocks
            {"split K",   4, 8192,  128, false, true},  // G32=8, 32 row tiles with scratch
            {"I8 MR4",    2, 2048, 1024, false, false}, // 64 blocks >= 2 * 30
            {"I8 MR2",    8, 2048, 1024, false, false}, // TC=8 excludes MR4
        };
        bool ok = true;
        for (const auto & c : cases) {
            if (!check_case(c)) {
                ok = false;
            }
        }
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "CUDA multi-projection test failed: %s\n", e.what());
        return 1;
    }
}
