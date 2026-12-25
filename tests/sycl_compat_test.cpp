// tests/sycl_compat_test.cpp - the Intel build's CUDA names (include/maya/sycl_compat) do what CUDA's do, on the GPU:
// the thread / block geometry, a warp as 32 consecutive threads, a block's shared array with __syncthreads, and the
// warp shuffles.  The kernels are written as the engines' are (the block sum is maya-ik2's bsum shape) and each
// result is compared bit for bit with the same order of operations on the CPU.
#include "maya/gpu_kernel.h"
#include <cuda_fp16.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kBlk = 256;

// the geometry every thread sees: [0] linear thread id, [1] block x, [2] block y, [3] lane, [4] blockDim.x, [5] gridDim.x
__global__ void geom_kernel(int* out) {
    const int gx = gridDim.x, bx = blockDim.x;
    const size_t i = ((size_t) blockIdx.y * gx + blockIdx.x) * bx + threadIdx.x;
    int* o = out + i * 6;
    o[0] = threadIdx.x;
    o[1] = blockIdx.x;
    o[2] = blockIdx.y;
    o[3] = (int) __shfl_sync(0xffffffffu, (int) threadIdx.x, 0);   // the warp's first thread
    o[4] = bx;
    o[5] = gx;
}

// a block's sum through its shared array (the engines' bsum)
__device__ float bsum(float v, float* sh) {
    const int t = threadIdx.x;
    sh[t] = v;
    __syncthreads();
    for (int o = blockDim.x >> 1; o > 0; o >>= 1) {
        if (t < o) sh[t] += sh[t + o];
        __syncthreads();
    }
    const float r = sh[0];
    __syncthreads();
    return r;
}
template <bool SQUARE>
__global__ void row_sum_kernel(const float* x, int D, float* y) {
    MAYA_SHARED(float, sh, kBlk);
    const float* xr = x + (size_t) blockIdx.x * D;
    float a = 0.0f;
    for (int d = threadIdx.x; d < D; d += kBlk) a += SQUARE ? xr[d] * xr[d] : xr[d];
    const float s = bsum(a, sh);
    if (threadIdx.x == 0) y[blockIdx.x] = s;
}

// a warp's sum by xor shuffles, then the warps' sums through the shared array
__device__ __forceinline__ float wsum(float v) {
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}
__global__ void warp_sum_kernel(const float* x, float* y_warp, float* y_down, float* y_up) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const float v = x[i];
    y_warp[i] = wsum(v);
    y_down[i] = __shfl_down_sync(0xffffffffu, v, 5);
    y_up[i] = __shfl_up_sync(0xffffffffu, v, 3);
}

// the other shapes of shared memory the engines use: a [warp][slot] array, a single value, and the run-time sized
// array of a launch with shared bytes.  y[block] = the block's warp sums added in warp order, + the count of threads
template <int NW>
__global__ void shapes_kernel(const float* x, float* y) {
    MAYA_SHARED2(float, part, NW, 2);
    MAYA_SHARED_VAR(int, n);
    MAYA_SHARED_DYN(float, v);
    const int t = threadIdx.x, w = t >> 5;
    v[t] = x[(size_t) blockIdx.x * blockDim.x + t];
    if (t == 0) n = (int) blockDim.x;
    __syncthreads();
    const float sum = wsum(v[t ^ 1]);   // (a neighbour's value: it came through the shared array)
    if ((t & 31) == 0) part[w][0] = sum, part[w][1] = (float) w;
    __syncthreads();
    if (t == 0) {
        float a = 0.0f;
        for (int i = 0; i < NW; i++) a += part[i][0] * (part[i][1] + 1.0f);
        y[blockIdx.x] = a + (float) n + (float) (sizeof(part) / sizeof(float));
    }
}

// float to FP16 in a kernel, and the FP16 limb split the experts' tensor-core form takes its input as (x = hi + lo):
// [i] hi's bits, [n + i] lo's bits.  "To FP16 and back" must round - a compiler that takes it for x leaves lo = 0.
__global__ void f16_limbs_kernel(const float* x, int n, uint16_t* o) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const __half hi = __float2half_rn(x[i]);
    o[i] = __half_as_ushort(hi);
    o[n + i] = __half_as_ushort(__float2half_rn(x[i] - __half2float(hi)));
}

int fails = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) fails++;
}

float cpu_tree(std::vector<float> sh) {
    for (size_t o = sh.size() >> 1; o > 0; o >>= 1)
        for (size_t t = 0; t < o; t++) sh[t] += sh[t + o];
    return sh[0];
}

}  // namespace

int main() {
    // (the products through cublasGemmEx are checked bit for bit against the CPU: the plain form's bits; the
    //  default's fused forms are checked on their own below)
#ifdef _WIN32
    _putenv_s("MAYA_SYCL_GEMM", "exact");
#else
    setenv("MAYA_SYCL_GEMM", "exact", 1);
#endif
#if defined(MAYA_USE_SYCL)
    try {
        const auto dev = maya::sycl_compat::default_queue().get_device();
        std::printf("device: %s | %s | driver %s\n", dev.get_info<sycl::info::device::name>().c_str(),
                    dev.get_platform().get_info<sycl::info::platform::name>().c_str(),
                    dev.get_info<sycl::info::device::driver_version>().c_str());
        std::printf("memory: %.1f GB, sub-group sizes:", (double) dev.get_info<sycl::info::device::global_mem_size>() / 1e9);
        for (size_t s : dev.get_info<sycl::info::device::sub_group_sizes>()) std::printf(" %zu", s);
        std::printf(", fp16 %d, fp64 %d\n", (int) dev.has(sycl::aspect::fp16), (int) dev.has(sycl::aspect::fp64));
    } catch (const sycl::exception& e) {
        std::printf("no GPU device: %s\n", e.what());
        return 2;
    }
#endif
    cudaStream_t s = 0;
    {   // geometry
        const int gx = 5, gy = 3, bx = 96;
        const size_t n = (size_t) gx * gy * bx;
        int* d = nullptr;
        cudaMalloc(&d, n * 6 * sizeof(int));
        MAYA_LAUNCH(dim3(gx, gy), bx, s, geom_kernel)(d);
        cudaStreamSynchronize(s);
        std::vector<int> h(n * 6);
        cudaMemcpy(h.data(), d, n * 6 * sizeof(int), cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int y = 0; y < gy; y++)
            for (int x = 0; x < gx; x++)
                for (int t = 0; t < bx; t++) {
                    const int* o = &h[(((size_t) y * gx + x) * bx + t) * 6];
                    ok = ok && o[0] == t && o[1] == x && o[2] == y && o[3] == (t & ~31) && o[4] == bx && o[5] == gx;
                }
        check(ok, "geometry: threadIdx / blockIdx / blockDim / gridDim, a warp = 32 consecutive threads");
        cudaFree(d);
    }
    {   // block sums through the shared array
        const int rows = 37, D = 1541;
        std::vector<float> x((size_t) rows * D);
        uint32_t r = 12345;
        for (float& v : x) {
            r = r * 1664525u + 1013904223u;
            v = ((int) (r >> 8) % 20001 - 10000) * 1.0e-3f;
        }
        float *dx = nullptr, *dy = nullptr, *dy2 = nullptr;
        cudaMalloc(&dx, x.size() * sizeof(float));
        cudaMalloc(&dy, rows * sizeof(float));
        cudaMalloc(&dy2, rows * sizeof(float));
        cudaMemcpy(dx, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice);
        MAYA_LAUNCH(rows, kBlk, s, row_sum_kernel<false>)(dx, D, dy);
        MAYA_LAUNCH(rows, kBlk, s, row_sum_kernel<true>)(dx, D, dy2);
        cudaStreamSynchronize(s);
        std::vector<float> y(rows), y2(rows);
        cudaMemcpy(y.data(), dy, rows * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(y2.data(), dy2, rows * sizeof(float), cudaMemcpyDeviceToHost);
        bool ok = true;
        int ok2 = 0;
        for (int i = 0; i < rows; i++) {
            std::vector<float> a(kBlk, 0.0f), a_mul(kBlk, 0.0f), a_fma(kBlk, 0.0f);
            for (int t = 0; t < kBlk; t++)
                for (int d = t; d < D; d += kBlk) {
                    const float v = x[(size_t) i * D + d];
                    a[t] += v;
                    volatile float p = v * v;   // (a separate multiply, never contracted)
                    a_mul[t] += p;
                    a_fma[t] = std::fma(v, v, a_fma[t]);
                }
            const float want = cpu_tree(a);
            ok = ok && std::memcmp(&want, &y[i], 4) == 0;
            const float wm = cpu_tree(a_mul), wf = cpu_tree(a_fma);
            if (std::memcmp(&wm, &y2[i], 4) == 0) ok2 |= 1;
            else if (std::memcmp(&wf, &y2[i], 4) == 0) ok2 |= 2;
            else ok2 |= 4;
        }
        check(ok, "block sum: shared array + __syncthreads, bit-equal to the CPU in the same order");
        check(ok2 == 1 || ok2 == 2, "block sum of squares: bit-equal to the CPU (one rule for every row)");
        std::printf("     a*a + s on this build: %s\n", ok2 == 1 ? "separate multiply and add" : ok2 == 2 ? "fused (FMA)" : "mixed");
        cudaFree(dx);
        cudaFree(dy);
        cudaFree(dy2);
    }
    {   // warp shuffles
        const int blocks = 7, bx = 128;
        const size_t n = (size_t) blocks * bx;
        std::vector<float> x(n);
        for (size_t i = 0; i < n; i++) x[i] = std::sin((float) i * 0.37f) * 3.0f + (float) (i % 13) * 0.125f;
        float* d[4] = {};
        for (auto& p : d) cudaMalloc(&p, n * sizeof(float));
        cudaMemcpy(d[0], x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        MAYA_LAUNCH(blocks, bx, s, warp_sum_kernel)(d[0], d[1], d[2], d[3]);
        cudaStreamSynchronize(s);
        std::vector<float> yw(n), yd(n), yu(n);
        cudaMemcpy(yw.data(), d[1], n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(yd.data(), d[2], n * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(yu.data(), d[3], n * sizeof(float), cudaMemcpyDeviceToHost);
        bool okw = true, okd = true, oku = true;
        for (size_t w0 = 0; w0 < n; w0 += 32) {
            float v[32], t[32];
            std::memcpy(v, &x[w0], sizeof v);
            for (int m = 16; m > 0; m >>= 1) {
                for (int l = 0; l < 32; l++) t[l] = v[l] + v[l ^ m];
                std::memcpy(v, t, sizeof v);
            }
            for (int l = 0; l < 32; l++) {
                okw = okw && std::memcmp(&v[l], &yw[w0 + l], 4) == 0;
                okd = okd && yd[w0 + l] == x[w0 + (l + 5 < 32 ? l + 5 : l)];
                oku = oku && yu[w0 + l] == x[w0 + (l >= 3 ? l - 3 : l)];
            }
        }
        check(okw, "warp sum: __shfl_xor_sync, bit-equal to the CPU in the same order");
        check(okd, "__shfl_down_sync: the lane 5 above, own value past the warp's end");
        check(oku, "__shfl_up_sync: the lane 3 below, own value before the warp's start");
        for (auto& p : d) cudaFree(p);
    }
    {   // a 2-D shared array, a shared value, a run-time sized shared array
        constexpr int NW = 4;
        const int blocks = 9, bx = NW * 32;
        const size_t n = (size_t) blocks * bx;
        std::vector<float> x(n), y(blocks);
        for (size_t i = 0; i < n; i++) x[i] = std::cos((float) i * 0.11f) * 2.0f + (float) (i % 5) * 0.5f;
        float *dx = nullptr, *dy = nullptr;
        cudaMalloc(&dx, n * sizeof(float));
        cudaMalloc(&dy, blocks * sizeof(float));
        cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        MAYA_LAUNCH_DYN(blocks, bx, bx * sizeof(float), s, shapes_kernel<NW>)(dx, dy);
        cudaStreamSynchronize(s);
        cudaMemcpy(y.data(), dy, blocks * sizeof(float), cudaMemcpyDeviceToHost);
        bool ok = true;
        for (int b = 0; b < blocks; b++) {
            float a = 0.0f;
            for (int w = 0; w < NW; w++) {
                float v[32], t[32];
                for (int l = 0; l < 32; l++) v[l] = x[(size_t) b * bx + ((w * 32 + l) ^ 1)];
                for (int m = 16; m > 0; m >>= 1) {
                    for (int l = 0; l < 32; l++) t[l] = v[l] + v[l ^ m];
                    std::memcpy(v, t, sizeof v);
                }
                const float p = v[0] * ((float) w + 1.0f);
                a += p;
            }
            const float want = a + (float) bx + (float) (NW * 2);
            ok = ok && std::memcmp(&want, &y[b], 4) == 0;
        }
        check(ok, "shared [warp][slot] array, shared value, run-time sized shared array: bit-equal to the CPU");
        cudaFree(dx);
        cudaFree(dy);
    }
    {   // FP16: the kernels' float -> FP16 bits are the CPU conversion's for every float, and the limb split on the GPU
        uint32_t bad = 0, first = 0;
        for (uint64_t u = 0; u < (1ull << 32); ++u) {
            const float f = __builtin_bit_cast(float, (uint32_t) u);
            const uint16_t want = __builtin_bit_cast(uint16_t, (_Float16) f);
            if (maya_sycl_f2h_bits(f) != want && !bad++) first = (uint32_t) u;
        }
        if (bad) std::printf("     %u floats differ, first bits 0x%08x\n", bad, first);
        check(bad == 0, "float -> FP16 bits by integer work = the CPU's conversion, all 2^32 floats");
        const int n = 1 << 16;
        std::vector<float> x(n);
        uint32_t seed = 12345u;
        for (int i = 0; i < n; i++) {
            seed = seed * 1664525u + 1013904223u;
            const float v = ((float) (seed >> 8) / 8388608.0f - 1.0f) * 3.0f;
            x[i] = i % 4 == 0 ? v * 1e-3f : i % 4 == 1 ? v * 40.0f : v;
        }
        std::vector<uint16_t> got(2 * (size_t) n);
        float* dx = nullptr;
        uint16_t* dout = nullptr;
        cudaMalloc(&dx, n * sizeof(float));
        cudaMalloc(&dout, got.size() * sizeof(uint16_t));
        cudaMemcpy(dx, x.data(), n * sizeof(float), cudaMemcpyHostToDevice);
        MAYA_LAUNCH(n / kBlk, kBlk, s, f16_limbs_kernel)(dx, n, dout);
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), dout, got.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        int off_hi = 0, off_lo = 0, lo_set = 0;
        for (int i = 0; i < n; i++) {
            const _Float16 hi = (_Float16) x[i];
            const uint16_t lo = __builtin_bit_cast(uint16_t, (_Float16) (x[i] - (float) hi));
            off_hi += got[i] != __builtin_bit_cast(uint16_t, hi);
            off_lo += got[(size_t) n + i] != lo;
            lo_set += (lo & 0x7FFFu) != 0;
        }
        if (off_hi || off_lo)
            std::printf("     hi: %d of %d off, lo: %d off (%d not zero on the CPU)\n", off_hi, n, off_lo, lo_set);
        check(off_hi == 0 && off_lo == 0 && lo_set > n / 2, "FP16 limb split (x = hi + lo) in a kernel: bit-equal to the CPU");
        cudaFree(dx);
        cudaFree(dout);
    }
    {   // the prompt's products (cublasGemmEx, the transpose of FP16 / BF16 weights times activations of the same
        // type): the patch kernel against the CPU's sums in the order of the inner index - sizes across a patch's
        // edge, a K that is no multiple of four, rows further apart than K, alpha and beta
        cublasHandle_t h = nullptr;
        cublasCreate(&h);
        cublasSetStream(h, s);
        // (few columns: the narrow patches; MAYA_SYCL_GEMM=t16: the wide one for them too)
        const int shapes[][4] = {{37, 11, 131, 131}, {64, 16, 128, 160}, {9, 1, 6, 6},   {130, 70, 257, 300},
                                 {33, 2, 131, 131},  {35, 3, 66, 70},    {41, 5, 37, 40}, {300, 1, 129, 130},
                                 {530, 40, 43, 50},  {513, 17, 131, 131}, {33, 17, 7, 9},  {600, 500, 16, 16},
                                 {70, 33, 131, 140}, {65, 100, 16, 20},   {200, 64, 67, 67}};
        // (17 columns or more: the shared-column kernel; 32 or more: the activations copied the other way round)
        bool ok = true, ok_lanes = true, ok_fused = true;
        [[maybe_unused]] bool ok_mkl = true;
        [[maybe_unused]] float worst_mkl = 0.0f;
        uint32_t seed = 99991u;
        for (const auto& sh : shapes)
            for (int type = 0; type < 2; ++type)
                for (int form = 0; form < 2; ++form) {
                    const int m = sh[0], n = sh[1], kk = sh[2], ld = sh[3];
                    const float alpha = form ? 0.75f : 1.0f, beta = form ? -0.5f : 0.0f;
                    std::vector<uint16_t> a((size_t) m * ld), b((size_t) n * ld);
                    std::vector<float> c0((size_t) m * n), want((size_t) m * n), got((size_t) m * n);
                    auto rnd = [&]() {
                        seed = seed * 1664525u + 1013904223u;
                        return ((float) (seed >> 8) / 8388608.0f - 1.0f) * 2.0f;
                    };
                    auto put = [&](float v) {
                        return type ? (uint16_t) (__builtin_bit_cast(uint32_t, v) >> 16)
                                    : __builtin_bit_cast(uint16_t, (_Float16) v);
                    };
                    auto val = [&](uint16_t u) {
                        return type ? __builtin_bit_cast(float, (uint32_t) u << 16)
                                    : (float) __builtin_bit_cast(_Float16, u);
                    };
                    for (auto& v : a) v = put(rnd());
                    for (auto& v : b) v = put(rnd());
                    for (auto& v : c0) v = rnd();
                    for (int j = 0; j < n; ++j)
                        for (int i = 0; i < m; ++i) {
                            float acc = 0.0f;
                            for (int l = 0; l < kk; ++l)
                                acc += val(a[(size_t) i * ld + l]) * val(b[(size_t) j * ld + l]);
                            const float c = c0[(size_t) j * m + i];
                            want[(size_t) j * m + i] = beta == 0.0f ? alpha * acc : alpha * acc + beta * c;
                        }
                    uint16_t *da = nullptr, *db = nullptr;
                    float* dc = nullptr;
                    cudaMalloc(&da, a.size() * 2), cudaMalloc(&db, b.size() * 2), cudaMalloc(&dc, c0.size() * 4);
                    cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice);
                    cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice);
                    cudaMemcpy(dc, c0.data(), c0.size() * 4, cudaMemcpyHostToDevice);
                    const cudaDataType dt = type ? CUDA_R_16BF : CUDA_R_16F;
                    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, kk, &alpha, da, dt, ld, db, dt, ld, &beta, dc,
                                 CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                    cudaStreamSynchronize(s);
                    cudaMemcpy(got.data(), dc, got.size() * 4, cudaMemcpyDeviceToHost);
                    int off = 0;
                    for (size_t i = 0; i < got.size(); ++i) off += std::memcmp(&got[i], &want[i], 4) != 0;
                    if (off)
                        std::printf("     m %d n %d k %d %s alpha %g beta %g: %d of %zu off\n", m, n, kk,
                                    type ? "BF16" : "FP16", alpha, beta, off, got.size());
                    ok = ok && off == 0;
                    // the opt-in form with the lanes along the inner index: the same sums in another order
                    cudaMemcpy(dc, c0.data(), c0.size() * 4, cudaMemcpyHostToDevice);
                    sycl::queue& q = maya::sycl_compat::queue_of(s);
                    if (type)
                        maya::sycl_compat::gemm_lanes<CUDA_R_16BF, 8, 8>(q, m, n, kk, alpha, da, ld, db, ld, beta, dc, m);
                    else
                        maya::sycl_compat::gemm_lanes<CUDA_R_16F, 8, 8>(q, m, n, kk, alpha, da, ld, db, ld, beta, dc, m);
                    cudaStreamSynchronize(s);
                    cudaMemcpy(got.data(), dc, got.size() * 4, cudaMemcpyDeviceToHost);
                    for (size_t i = 0; i < got.size(); ++i) ok_lanes = ok_lanes && std::fabs(got[i] - want[i]) <= 2e-3f;
                    // the default's forms with a term fused into its sum (the order of the inner index, one rounding a term)
                    for (int fu = 0; fu < 2; ++fu) {
                        cudaMemcpy(dc, c0.data(), c0.size() * 4, cudaMemcpyHostToDevice);
                        if (fu == 0 && type)
                            maya::sycl_compat::gemm_cols<CUDA_R_16BF, 8, 4, 8, true>(q, m, n, kk, alpha, da, ld, db, ld,
                                                                                    beta, dc, m);
                        else if (fu == 0)
                            maya::sycl_compat::gemm_cols<CUDA_R_16F, 8, 4, 8, true>(q, m, n, kk, alpha, da, ld, db, ld,
                                                                                   beta, dc, m);
                        else if (type)
                            maya::sycl_compat::gemm_rows<CUDA_R_16BF, true, 2, 16, 8, true>(q, m, n, kk, alpha, da, ld, 0,
                                                                                            db, ld, 0, beta, dc, m, 0, 1);
                        else
                            maya::sycl_compat::gemm_rows<CUDA_R_16F, true, 2, 16, 8, true>(q, m, n, kk, alpha, da, ld, 0,
                                                                                           db, ld, 0, beta, dc, m, 0, 1);
                        cudaStreamSynchronize(s);
                        cudaMemcpy(got.data(), dc, got.size() * 4, cudaMemcpyDeviceToHost);
                        for (size_t i = 0; i < got.size(); ++i)
                            ok_fused = ok_fused && std::fabs(got[i] - want[i]) <= 2e-3f;
                    }
#if defined(MAYA_SYCL_ONEMKL) || defined(MAYA_SYCL_ONEMKL_SHIM)
                    if (!type && maya::sycl_compat::onemkl_ready()) {   // (oneMKL's product, FP16, where its libraries are)
                        cudaMemcpy(dc, c0.data(), c0.size() * 4, cudaMemcpyHostToDevice);
                        ok_mkl = ok_mkl && maya::sycl_compat::gemm_mkl(q, true, m, n, kk, alpha, da, CUDA_R_16F, ld, 0, db,
                                                                       ld, 0, beta, dc, CUDA_R_32F, m, 0, 1);
                        cudaStreamSynchronize(s);
                        cudaMemcpy(got.data(), dc, got.size() * 4, cudaMemcpyDeviceToHost);
                        for (size_t i = 0; i < got.size(); ++i) {
                            ok_mkl = ok_mkl && std::fabs(got[i] - want[i]) <= 2e-3f;
                            worst_mkl = std::max(worst_mkl, std::fabs(got[i] - want[i]));
                        }
                    }
#endif
                    cudaFree(da), cudaFree(db), cudaFree(dc);
                }
        check(ok, "FP16 / BF16 products (the patch and shared-column kernels): bit-equal to the CPU's sums in the order of "
                  "the inner index");
        check(ok_lanes, "FP16 / BF16 products, the lanes along the inner index (opt-in): the CPU's sums within 2e-3");
        check(ok_fused, "FP16 / BF16 products, a term fused into its sum (the default): the CPU's sums within 2e-3");
#if defined(MAYA_SYCL_ONEMKL) || defined(MAYA_SYCL_ONEMKL_SHIM)
        if (maya::sycl_compat::onemkl_ready()) {
            std::printf("     oneMKL FP16 products: at most %.3g off the CPU's sums\n", worst_mkl);
            check(ok_mkl, "FP16 products by oneMKL: the CPU's sums within 2e-3");
        } else {
            std::printf("     oneMKL's libraries not found: its products not tested\n");
        }
#endif
        cublasDestroy(h);
    }
    {   // the patch kernel's other forms: FP32 inputs, and op(A) = A itself (C [i][j] = the sum over l of
        // A [l][i] B [j][l]) for the three types - against the CPU's sums in the order of the inner index; sizes
        // across a patch's edge, an M under a patch's rows, a K that is no multiple of four, a batch, alpha and beta
        cublasHandle_t h = nullptr;
        cublasCreate(&h);
        cublasSetStream(h, s);
        const int shapes[][5] = {{37, 11, 131, 140, 2}, {64, 16, 128, 160, 1}, {5, 3, 7, 9, 3}, {128, 70, 301, 310, 3},
                                 {130, 9, 16, 133, 1},  {130, 70, 37, 133, 2},  {64, 33, 8, 70, 1},  {70, 530, 21, 80, 1}};
        // m, n, k, ld (>= m and >= k), batch (the last three and the fourth: the shared-column kernel)
        bool ok = true;
        uint32_t seed = 7717u;
        for (const auto& sh : shapes)
            for (int type = 0; type < 3; ++type)        // FP16, BF16, FP32
                for (int at = 0; at < 2; ++at) {
                    if (at && type < 2) continue;       // (the block above)
                    for (int form = 0; form < 2; ++form) {
                        const int m = sh[0], n = sh[1], kk = sh[2], ld = sh[3], nb = sh[4];
                        const float alpha = form ? 0.75f : 1.0f, beta = form ? -0.5f : 0.0f;
                        const size_t es = type == 2 ? 4 : 2;
                        const size_t sa = (size_t) (at ? m : kk) * ld + 5, sb = (size_t) n * ld + 3,
                                     sc = (size_t) m * n + 2;   // (a matrix's elements, and its stride in a batch)
                        std::vector<float> af(sa * nb), bf(sb * nb), c0(sc * nb), want(sc * nb), got(sc * nb);
                        std::vector<uint8_t> a(af.size() * es), b(bf.size() * es);
                        auto rnd = [&]() {
                            seed = seed * 1664525u + 1013904223u;
                            return ((float) (seed >> 8) / 8388608.0f - 1.0f) * 2.0f;
                        };
                        auto fill = [&](std::vector<float>& f, std::vector<uint8_t>& raw) {   // (f: the stored values)
                            for (size_t i = 0; i < f.size(); ++i) {
                                const float v = rnd();
                                if (type == 2) {
                                    f[i] = v;
                                    std::memcpy(&raw[i * 4], &v, 4);
                                } else {
                                    const uint16_t u = type ? (uint16_t) (__builtin_bit_cast(uint32_t, v) >> 16)
                                                            : __builtin_bit_cast(uint16_t, (_Float16) v);
                                    f[i] = type ? __builtin_bit_cast(float, (uint32_t) u << 16)
                                                : (float) __builtin_bit_cast(_Float16, u);
                                    std::memcpy(&raw[i * 2], &u, 2);
                                }
                            }
                        };
                        fill(af, a);
                        fill(bf, b);
                        for (auto& v : c0) v = rnd();
                        want = c0;
                        for (int q = 0; q < nb; ++q)
                            for (int j = 0; j < n; ++j)
                                for (int i = 0; i < m; ++i) {
                                    float acc = 0.0f;
                                    for (int l = 0; l < kk; ++l)
                                        acc += af[q * sa + (at ? (size_t) i * ld + l : (size_t) l * ld + i)] *
                                               bf[q * sb + (size_t) j * ld + l];
                                    float& c = want[q * sc + (size_t) j * m + i];
                                    c = beta == 0.0f ? alpha * acc : alpha * acc + beta * c;
                                }
                        void *da = nullptr, *db = nullptr;
                        float* dc = nullptr;
                        cudaMalloc(&da, a.size()), cudaMalloc(&db, b.size()), cudaMalloc(&dc, c0.size() * 4);
                        cudaMemcpy(da, a.data(), a.size(), cudaMemcpyHostToDevice);
                        cudaMemcpy(db, b.data(), b.size(), cudaMemcpyHostToDevice);
                        cudaMemcpy(dc, c0.data(), c0.size() * 4, cudaMemcpyHostToDevice);
                        const cudaDataType dt = type == 2 ? CUDA_R_32F : type ? CUDA_R_16BF : CUDA_R_16F;
                        cublasGemmStridedBatchedEx(h, at ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, m, n, kk, &alpha, da,
                                                   dt, ld, (long long) sa, db, dt, ld, (long long) sb, &beta, dc,
                                                   CUDA_R_32F, m, (long long) sc, nb, CUBLAS_COMPUTE_32F,
                                                   CUBLAS_GEMM_DEFAULT);
                        cudaStreamSynchronize(s);
                        cudaMemcpy(got.data(), dc, got.size() * 4, cudaMemcpyDeviceToHost);
                        int off = 0;
                        for (size_t i = 0; i < got.size(); ++i) off += std::memcmp(&got[i], &want[i], 4) != 0;
                        if (off)
                            std::printf("     %s m %d n %d k %d batch %d type %d alpha %g beta %g: %d of %zu off\n",
                                        at ? "T" : "N", m, n, kk, nb, type, alpha, beta, off, got.size());
                        ok = ok && off == 0;
                        cudaFree(da), cudaFree(db), cudaFree(dc);
                    }
                }
        check(ok, "FP32 products and the products of A itself (the patch kernel's other forms): bit-equal to the CPU's "
                  "sums in the order of the inner index");
        cublasDestroy(h);
    }
    {   // events that order two streams: a stream's copy waits for the other stream's fills, nothing waited for by the
        // host between them; a query is true once the work is done; a timing event is recorded by waiting
        cudaStream_t sa = nullptr, sb = nullptr;
        cudaStreamCreate(&sa), cudaStreamCreate(&sb);
        cudaEvent_t ev = nullptr, ev2 = nullptr, tm = nullptr;
        cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
        cudaEventCreateWithFlags(&ev2, cudaEventDisableTiming);
        cudaEventCreate(&tm);
        const size_t n = (size_t) 64 << 20;
        unsigned char *src = nullptr, *dst = nullptr;
        cudaMalloc(&src, n), cudaMalloc(&dst, n);
        bool ok = cudaEventQuery(ev) == cudaSuccess;   // (never recorded: nothing to wait for)
        std::vector<unsigned char> got(n);
        int bad = 0;
        for (int round = 0; round < 8; ++round) {
            cudaMemsetAsync(dst, 0, n, sb);
            for (int i = 0; i < 4; ++i) cudaMemsetAsync(src, round * 4 + i + 1, n, sa);   // (the last fill counts)
            cudaEventRecord(ev, sa);
            cudaStreamWaitEvent(sb, ev, 0);
            cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, sb);
            cudaEventRecord(ev2, sb);
            cudaStreamWaitEvent(sa, ev2, 0);
            cudaMemsetAsync(src, 0xee, n, sa);   // (after the copy has read it)
            cudaEventSynchronize(ev2);
            ok = ok && cudaEventQuery(ev) == cudaSuccess && cudaEventQuery(ev2) == cudaSuccess;
            cudaStreamSynchronize(sa);
            cudaMemcpy(got.data(), dst, n, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < n; i += 4099) bad += got[i] != (unsigned char) (round * 4 + 4);
            bad += got[n - 1] != (unsigned char) (round * 4 + 4);
        }
        cudaMemsetAsync(src, 1, n, sa);
        cudaEventRecord(tm, sa);
        ok = ok && cudaEventQuery(tm) == cudaSuccess;
        check(ok && bad == 0, "events: a stream waits for another stream's event, the host does not; queries and "
                              "waits see the real work");
        cudaEventDestroy(ev), cudaEventDestroy(ev2), cudaEventDestroy(tm);
        cudaStreamDestroy(sa), cudaStreamDestroy(sb);
        cudaFree(src), cudaFree(dst);
    }
#if defined(MAYA_USE_SYCL) && !defined(MAYA_USE_HIP)
    {   // dynamic shared memory attributes respect min(local_mem_size, MAYA_SYCL_DYN_SHARED_BYTES)
        int optin = 0, blocks_ok = 0, blocks_over = -1;
        cudaDeviceProp prop{};
        const bool ok_q = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) == cudaSuccess &&
                          cudaGetDeviceProperties(&prop, 0) == cudaSuccess &&
                          optin > 0 && optin <= MAYA_SYCL_DYN_SHARED_BYTES &&
                          prop.sharedMemPerBlockOptin == (size_t) optin &&
                          prop.sharedMemPerBlock >= (size_t) optin;
        const bool ok_set =
            cudaFuncSetAttribute((void*) 0, cudaFuncAttributeMaxDynamicSharedMemorySize, optin) == cudaSuccess &&
            cudaFuncSetAttribute((void*) 0, cudaFuncAttributeMaxDynamicSharedMemorySize, optin + 16) ==
                cudaErrorInvalidValue &&
            cudaFuncSetAttribute((void*) 0, cudaFuncAttributeMaxDynamicSharedMemorySize, -1) == cudaErrorInvalidValue;
        const bool ok_occ =
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_ok, (void*) 0, 256, (size_t) optin) == cudaSuccess &&
            blocks_ok >= 1 &&
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_over, (void*) 0, 256, (size_t) optin + 16) ==
                cudaSuccess &&
            blocks_over == 0;
        check(ok_q && ok_set && ok_occ,
              "dynamic shared memory attributes: optin, cudaFuncSetAttribute, and occupancy respect compiled cap");
    }
#endif
    std::printf("%s\n", fails ? "sycl_compat_test: FAILED" : "sycl_compat_test: all passed");
    return fails ? 1 : 0;
}
