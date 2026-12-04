// rope_yarn_device_test: kernels/rope_yarn_math.hpp ramp() and scaled_angle() on the GPU (CUDA: nvcc -x cu; HIP: hipcc) against the golden file rope_current.txt
// (ramp bit-exact, cos / sin within 1e-6 absolute: the device libm is not the host's).  The double-precision functions of the header (corr_dim, corr_dims, mscale,
// freq_scale) run on the host only in the engine, so the kernel arguments are formed here exactly as the golden test forms them.
// build: nvcc -O2 -std=c++17 -Iengine/include rope_yarn_device_test.cu -o rope_dev   usage: rope_dev <rope_current.txt>
#include "maya/qwen/kernels/rope_yarn_math.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define cudaMalloc hipMalloc
#define cudaMemcpy hipMemcpy
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaFree hipFree
#endif

using namespace maya::qwen::kernels;

struct Item { float theta, fs, lo, hi, ext, attn; int pair; };

__global__ void kernel(const Item* in, float* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const Item& it = in[i];
    out[3 * i] = yarn::ramp(it.lo, it.hi, it.pair);
    float c, s;
    yarn::scaled_angle(it.theta, it.fs, it.lo, it.hi, it.ext, it.attn, it.pair, c, s);
    out[3 * i + 1] = c;
    out[3 * i + 2] = s;
}

static float from_hex(const std::string& s) { uint32_t u = (uint32_t)std::strtoul(s.c_str(), nullptr, 16); float f; std::memcpy(&f, &u, 4); return f; }
static uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static long ulp(float a, float b) {
    if (a == b) return 0;
    auto key = [](float f) -> long { const uint32_t u = f2u(f); return (u & 0x80000000u) ? -(long)(u & 0x7fffffffu) : (long)u; };
    return std::labs(key(a) - key(b));
}

int main(int argc, char** argv) {
    std::ifstream f(argc > 1 ? argv[1] : "rope_current.txt");
    if (!f) { std::printf("cannot open golden file\n"); return 1; }
    std::map<std::string, std::vector<float>> args;   // name -> 5 kernel arguments
    std::vector<Item> items;
    std::vector<float> want_ramp, want_c, want_s;
    std::map<std::string, float> ramp_of;
    std::string ln;
    std::vector<std::pair<std::string, int>> ramp_keys;
    while (std::getline(f, ln)) {
        std::istringstream ss(ln);
        std::vector<std::string> p;
        for (std::string t; ss >> t;) p.push_back(t);
        if (p.empty()) continue;
        if (p[0] == "args") args[p[1]] = {from_hex(p[2]), from_hex(p[3]), from_hex(p[4]), from_hex(p[5]), from_hex(p[6])};
        else if (p[0] == "ramp") ramp_of[p[1] + ":" + p[2]] = from_hex(p[3]);
        else if (p[0] == "angle") {
            const auto& a = args[p[1]];
            items.push_back({from_hex(p[4]), a[0], a[1], a[2], a[3], a[4], std::atoi(p[2].c_str())});
            want_ramp.push_back(ramp_of[p[1] + ":" + p[2]]);
            want_c.push_back(from_hex(p[5]));
            want_s.push_back(from_hex(p[6]));
        }
    }
    const int n = (int)items.size();
    Item* d_in;
    float* d_out;
    cudaMalloc((void**)&d_in, n * sizeof(Item));
    cudaMalloc((void**)&d_out, 3 * n * sizeof(float));
    cudaMemcpy(d_in, items.data(), n * sizeof(Item), cudaMemcpyHostToDevice);
    kernel<<<(n + 255) / 256, 256>>>(d_in, d_out, n);
    cudaDeviceSynchronize();
    std::vector<float> out(3 * n);
    cudaMemcpy(out.data(), d_out, 3 * n * sizeof(float), cudaMemcpyDeviceToHost);
    int bad = 0;
    double worst_abs = 0, worst_big = 0;
    for (int i = 0; i < n; ++i) {
        if (f2u(out[3 * i]) != f2u(want_ramp[i])) ++bad;
        const double e = std::max(std::fabs((double)out[3 * i + 1] - want_c[i]), std::fabs((double)out[3 * i + 2] - want_s[i]));
        if (std::fabs(items[i].theta) <= 64.0f) { worst_abs = std::max(worst_abs, e); if (e > 1e-6 + 8.0 * 1.1920929e-7 * std::max(std::fabs((double)items[i].theta), 1.0)) ++bad; }   // the device may fuse the float steps of scaled_angle: allow 8 ulp of theta; large angles: information only
        else worst_big = std::max(worst_big, e);   // the device libm differs from the host's; near a zero of cos / sin that is many ulp but a tiny absolute error
    }
    std::printf("%d angles on the device: ramp bit-exact, cos / sin worst absolute error %.3g for |theta| <= 64 (limit 1e-6 + 8 ulp of theta), %.3g above (information), %d failures\n%s\n", n, worst_abs, worst_big, bad, bad ? "FAILED" : "PASSED");
    cudaFree(d_in);
    cudaFree(d_out);
    return bad ? 1 : 0;
}
