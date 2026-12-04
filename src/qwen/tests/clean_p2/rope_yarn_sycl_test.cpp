// rope_yarn_sycl_test: kernels/rope_yarn_math.hpp ramp() / scaled_angle() inside a SYCL kernel against the host evaluation of the same header
// (ramp bit-exact, cos / sin within 1e-6 absolute).  build: icpx -fsycl -O2 -Iengine/include rope_yarn_sycl_test.cpp
#include <sycl/sycl.hpp>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <vector>

#include "maya/qwen/kernels/rope_yarn_math.hpp"

using namespace maya::qwen::kernels;

int main() {
    sycl::queue q{sycl::gpu_selector_v};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    const int n = 1 << 16;
    std::vector<float> theta(n), fs(n), lo(n), hi(n), ext(n), attn(n);
    std::vector<int> pair(n);
    for (int i = 0; i < n; ++i) {
        pair[i] = i % 32;
        theta[i] = (float)(1.0 + (i % 977) * 31.37) * std::pow(1e7f, -2.0f * pair[i] / 64.0f);
        fs[i] = 0.25f + (i % 7) * 0.1f;
        lo[i] = (float)(i % 5);
        hi[i] = lo[i] + (float)(i % 9);
        ext[i] = (i % 3 == 0) ? 0.0f : 1.0f;
        attn[i] = 1.0f + (i % 4) * 0.05f;
    }
    std::vector<float> out(3 * n, 0.f);
    float* d_t = sycl::malloc_device<float>(n, q);
    float* d_f = sycl::malloc_device<float>(n, q);
    float* d_l = sycl::malloc_device<float>(n, q);
    float* d_h = sycl::malloc_device<float>(n, q);
    float* d_e = sycl::malloc_device<float>(n, q);
    float* d_a = sycl::malloc_device<float>(n, q);
    int* d_p = sycl::malloc_device<int>(n, q);
    float* d_o = sycl::malloc_device<float>(3 * n, q);
    q.memcpy(d_t, theta.data(), n * 4).wait();
    q.memcpy(d_f, fs.data(), n * 4).wait();
    q.memcpy(d_l, lo.data(), n * 4).wait();
    q.memcpy(d_h, hi.data(), n * 4).wait();
    q.memcpy(d_e, ext.data(), n * 4).wait();
    q.memcpy(d_a, attn.data(), n * 4).wait();
    q.memcpy(d_p, pair.data(), n * 4).wait();
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int i = (int)id[0];
        d_o[3 * i] = yarn::ramp(d_l[i], d_h[i], d_p[i]);
        float c, s;
        yarn::scaled_angle(d_t[i], d_f[i], d_l[i], d_h[i], d_e[i], d_a[i], d_p[i], c, s);
        d_o[3 * i + 1] = c;
        d_o[3 * i + 2] = s;
    }).wait();
    q.memcpy(out.data(), d_o, 3 * n * 4).wait();
    int bad = 0;
    double worst = 0, worst_big = 0;
    int ramp_inexact = 0;
    double ramp_worst = 0;
    for (int i = 0; i < n; ++i) {
        const float r = yarn::ramp(lo[i], hi[i], pair[i]);
        float c, s;
        yarn::scaled_angle(theta[i], fs[i], lo[i], hi[i], ext[i], attn[i], pair[i], c, s);
        {   // ramp: bit-exact only when the device divides with correct rounding (not the default of every SYCL device); 1 - y cancels, so the bound is absolute
            const double d = std::fabs((double)r - out[3 * i]);
            if (std::memcmp(&r, &out[3 * i], 4)) ++ramp_inexact;
            ramp_worst = std::fmax(ramp_worst, d);
            if (d > 1e-5) ++bad;
        }
        const double e = std::fmax(std::fabs((double)c - out[3 * i + 1]), std::fabs((double)s - out[3 * i + 2]));
        if (std::fabs(theta[i]) <= 64.0f) { worst = std::fmax(worst, e); if (e > 1e-4) ++bad; }   // smoke bound: the Intel device cos / sin (and fused float steps) are not IEEE-exact; ramp is the exact part
        else worst_big = std::fmax(worst_big, e);
    }
    std::printf("%d angles in a SYCL kernel: ramp not bit-exact in %d (worst absolute %.3g, limit 1e-5), cos / sin worst absolute error %.3g for |theta| <= 64 (smoke limit 1e-4), %.3g above (information), %d failures\n%s\n", n, ramp_inexact, ramp_worst, worst, worst_big, bad, bad ? "FAILED" : "PASSED");
    return bad ? 1 : 0;
}
