// Run on an sm_80+ GPU: compare the opt-in wide Q8_0 GEMV with two 16-column calls.
#include "../src/ds4/ds4_gguf.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

// ds4_kernels.cu installs its graph launch hook at load through glm_fast.cu's setter (MAYA_DS4_GRAPHS). This test
// links ds4_kernels.cu without glm_fast.cu and never captures a graph, so here the setter does nothing.
extern "C" void glmf_install_launch_hook(void (*)(const void*, dim3, dim3, size_t, cudaStream_t, const void*, int)) {}

namespace gg = maya::ds4::gguf;
namespace x3 = maya::kernels::exl3;

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); std::exit(1); } } while (0)

__global__ void fill_w(uint8_t* w, size_t bytes) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < bytes; i += (size_t) gridDim.x * blockDim.x) {
        const int j = (int) (i % 34);
        w[i] = j == 0 ? 0 : j == 1 ? 0x38 : (uint8_t) ((i * 37 + i / 34 * 13) & 255);
    }
}
__global__ void fill_x(float* x, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        x[i] = (float) ((int) ((i * 29 + i / 31) % 251) - 125) / 31.0f;
}

static bool run_shape(int n, int k) {
    const size_t wb = (size_t) n * gg::q8_row_bytes(k), xn = (size_t) 32 * k, yn = (size_t) 32 * n;
    uint8_t* w = nullptr; float *x = nullptr, *a[3] = {}, *b[3] = {}, *scale = nullptr; int8_t* q = nullptr;
    CK(cudaMalloc(&w, wb)); CK(cudaMalloc(&x, xn * sizeof(float)));
    CK(cudaMalloc(&q, xn)); CK(cudaMalloc(&scale, xn / 32 * sizeof(float)));
    for (int i = 0; i < 3; ++i) { CK(cudaMalloc(&a[i], yn * sizeof(float))); CK(cudaMalloc(&b[i], yn * sizeof(float))); }
    fill_w<<<256, 256>>>(w, wb); fill_x<<<256, 256>>>(x, xn);
    CK(cudaGetLastError());
    for (int c = 0; c < 32; ++c) gg::q8_round(x + (size_t) c * k, k, q + (size_t) c * k, scale + (size_t) c * (k / 32), 0);
    CK(cudaDeviceSynchronize());
    x3::Mat mat{}; mat.fmt = gg::kFmtQ8_0; mat.k = k; mat.n = n; mat.raw = w;
    cudaEvent_t start, end; CK(cudaEventCreate(&start)); CK(cudaEventCreate(&end));
    std::vector<float> ha(yn), hb(yn);
    bool ok = true;
    for (int cols : {17, 20, 24, 25, 32}) for (int nj : {1, 2, 3}) for (int pre_on : {0, 1}) {
        x3::MvJob ja[3]{}, jb[3]{};
        for (int i = 0; i < nj; ++i) {
            ja[i].m = jb[i].m = &mat; ja[i].xf = jb[i].xf = x;
            ja[i].y = a[i]; jb[i].y = b[i]; ja[i].ncol = jb[i].ncol = cols;
            ja[i].xf_cs = jb[i].xf_cs = k; ja[i].y_cs = jb[i].y_cs = n;
            ja[i].alpha = jb[i].alpha = 1.0f;
        }
        gg::PreQ8 pre{}; pre.x = x; pre.q = q; pre.d = scale; pre.k = k; pre.rows = cols;
        if (!gg::mv_can_wide32(jb, nj)) { std::fprintf(stderr, "wide predicate rejected %d columns\n", cols); return false; }
        if (cols == 17 && nj == 1 && !pre_on) {
            x3::Mat bad = mat;
            x3::MvJob probe = jb[0]; probe.m = &bad;
            bad.fmt = gg::kFmtBF16;
            if (gg::mv_can_wide32(&probe, 1)) return false;
            bad = mat; bad.raw = w + 2;
            if (gg::mv_can_wide32(&probe, 1)) return false;
            bad = mat; bad.k = k - 32;
            if (gg::mv_can_wide32(&probe, 1)) return false;
            bad = mat; probe.ncol = 33;
            if (gg::mv_can_wide32(&probe, 1)) return false;
        }
        const auto sliced = [&]() {
            for (int base = 0; base < cols; base += 16) {
                x3::MvJob p[3];
                for (int i = 0; i < nj; ++i) {
                    p[i] = ja[i]; p[i].xf += (size_t) base * k; p[i].y += (size_t) base * n;
                    p[i].ncol = std::min(16, cols - base);
                }
                gg::PreQ8 pp = pre;
                pp.x += (size_t) base * k; pp.q += (size_t) base * k; pp.d += (size_t) base * (k / 32);
                pp.rows = std::min(16, cols - base);
                if (!gg::mv(p, nj, 0, pre_on ? &pp : nullptr)) return false;
            }
            return true;
        };
        const auto wide = [&]() { return gg::mv(jb, nj, 0, pre_on ? &pre : nullptr); };
        if (!sliced() || !wide()) return false;
        CK(cudaDeviceSynchronize());
        for (int i = 0; i < nj; ++i) {
            CK(cudaMemcpy(ha.data(), a[i], (size_t) cols * n * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hb.data(), b[i], (size_t) cols * n * 4, cudaMemcpyDeviceToHost));
            size_t diff = 0;
            for (size_t j = 0; j < (size_t) cols * n; ++j) diff += std::memcmp(&ha[j], &hb[j], 4) != 0;
            if (diff) { std::fprintf(stderr, "FAIL n=%d k=%d cols=%d jobs=%d pre=%d job=%d diffs=%zu\n", n,k,cols,nj,pre_on,i,diff); ok = false; }
        }
        auto timed = [&](bool is_wide) {
            CK(cudaEventRecord(start));
            for (int rep = 0; rep < 3; ++rep) if (!(is_wide ? wide() : sliced())) std::exit(1);
            CK(cudaEventRecord(end)); CK(cudaEventSynchronize(end)); float ms = 0; CK(cudaEventElapsedTime(&ms, start, end)); return ms / 3;
        };
        const float base = timed(false), fast = timed(true);
        std::printf("n=%d k=%d cols=%d jobs=%d pre=%d sliced_ms=%.4f wide_ms=%.4f speedup=%.3f\n",
                    n, k, cols, nj, pre_on, base, fast, base / fast);
        std::fflush(stdout);
    }
    CK(cudaEventDestroy(start)); CK(cudaEventDestroy(end));
    for (int i = 0; i < 3; ++i) { CK(cudaFree(a[i])); CK(cudaFree(b[i])); }
    CK(cudaFree(scale)); CK(cudaFree(q)); CK(cudaFree(x)); CK(cudaFree(w));
    return ok;
}

int main() {
#if defined(_WIN32)
    _putenv_s("MAYA_DS4_Q8MV_NC32", "1");
#else
    setenv("MAYA_DS4_Q8MV_NC32", "1", 1);
#endif
    int major = 0; CK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0));
    if (major < 8) { std::fprintf(stderr, "requires sm_80+\n"); return 77; }
    bool ok = true;
    for (auto shape : {std::pair<int,int>{7168,7168}, {2048,7168}, {1536,7168}, {24576,1536}, {129280,7168}})
        ok = run_shape(shape.first, shape.second) && ok;
    return ok ? 0 : 1;
}
