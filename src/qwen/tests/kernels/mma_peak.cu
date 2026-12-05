// mma_peak.cu - what the tensor cores of this card really deliver for mma.sync m16n8k16 fp16 (fp32 and fp16 accumulate), measured with independent accumulator chains.
//   mma_peak            prints TFLOP/s per accumulate type at 4 / 8 / 16 warps per SM
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); return 2; } } while (0)

__device__ __forceinline__ void mma_f32(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(uint32_t (&c)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

template <bool F32>
__global__ void peak(int iters, float* out) {
    uint32_t a[4] = {0x3c003c00u + threadIdx.x, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b0 = 0x3c003c00u, b1 = 0x3c003c00u;
    float cf[8][4];
    uint32_t ch[8][2];
    for (int i = 0; i < 8; ++i) { for (int j = 0; j < 4; ++j) cf[i][j] = 0.f; ch[i][0] = ch[i][1] = 0; }
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (F32) mma_f32(cf[i], a, b0, b1); else mma_f16(ch[i], a, b0, b1);
        }
    }
    float s = 0.f;
    for (int i = 0; i < 8; ++i) { s += cf[i][0] + cf[i][3]; s += __uint_as_float(ch[i][0]) * 1e-30f; }
    if (s == 12345.f) out[0] = s;
}

template <bool F32>
static int run(const char* name, int sms, float* d) {
    for (int wps : {4, 8, 16}) {
        const int threads = wps * 32;   // one block per SM
        const int iters = 20000;
        peak<F32><<<sms, threads>>>(iters, d);
        CK(cudaDeviceSynchronize());
        cudaEvent_t a, b;
        cudaEventCreate(&a); cudaEventCreate(&b);
        cudaEventRecord(a);
        peak<F32><<<sms, threads>>>(iters, d);
        cudaEventRecord(b);
        CK(cudaEventSynchronize(b));
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        const double flop = static_cast<double>(sms) * wps * iters * 8 * 4096.0;
        std::printf("  %s accumulate, %2d warps/SM: %7.1f TFLOP/s  (%.2f ms)\n", name, wps, flop / (ms * 1e-3) / 1e12, ms);
    }
    return 0;
}

int main() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("device %s (sm_%d%d, %d SMs, %.0f MHz)\n", p.name, p.major, p.minor, p.multiProcessorCount, p.clockRate / 1000.0);
    float* d;
    CK(cudaMalloc(&d, 16));
    if (run<true>("fp32", p.multiProcessorCount, d)) return 2;
    if (run<false>("fp16", p.multiProcessorCount, d)) return 2;
    return 0;
}
