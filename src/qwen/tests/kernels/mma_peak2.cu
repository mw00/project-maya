// mma_peak2.cu - mma.sync variants on this card: fp16 / bf16 m16n8k16 (fp32 accumulate), fp16 m16n8k8, tf32 m16n8k8; TFLOP/s and the SM clock seen while running.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); return 2; } } while (0)

template <int V>
__global__ void peak(int iters, float* out) {
    uint32_t a[4] = {0x3c003c00u + threadIdx.x, 0x3c003c00u, 0x3c003c00u, 0x3c003c00u}, b0 = 0x3c003c00u, b1 = 0x3c003c00u;
    float c[8][4];
    for (int i = 0; i < 8; ++i) for (int j = 0; j < 4; ++j) c[i][j] = 0.f;
    for (int it = 0; it < iters; ++it) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#if defined(__CUDA_ARCH__)
            if (V == 0)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            else if (V == 1)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
            else if (V == 2)
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(b0));
            else
                asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(c[i][0]), "+f"(c[i][1]), "+f"(c[i][2]), "+f"(c[i][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
        }
    }
    float s = 0.f;
    for (int i = 0; i < 8; ++i) s += c[i][0] + c[i][3];
    if (s == 12345.f) out[0] = s;
}

template <int V>
static int run(const char* name, double flop_per_mma, int sms, float* d) {
    const int wps = 8, threads = wps * 32, iters = 4000;
    peak<V><<<sms, threads>>>(iters, d);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a);
    peak<V><<<sms, threads>>>(iters, d);
    cudaEventRecord(b);
    CK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    const double flop = static_cast<double>(sms) * wps * iters * 8 * flop_per_mma;
    std::printf("  %-22s %7.1f TFLOP/s  (%.2f ms)\n", name, flop / (ms * 1e-3) / 1e12, ms);
    return 0;
}

int main() {
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, 0));
    std::printf("device %s (sm_%d%d, %d SMs)\n", p.name, p.major, p.minor, p.multiProcessorCount);
    float* d;
    CK(cudaMalloc(&d, 16));
    for (int rep = 0; rep < 2; ++rep) {
        if (run<0>("fp16 m16n8k16 f32acc", 4096.0, p.multiProcessorCount, d)) return 2;
        if (run<1>("bf16 m16n8k16 f32acc", 4096.0, p.multiProcessorCount, d)) return 2;
        if (run<2>("fp16 m16n8k8  f32acc", 2048.0, p.multiProcessorCount, d)) return 2;
        if (run<3>("tf32 m16n8k8  f32acc", 2048.0, p.multiProcessorCount, d)) return 2;
        std::printf("  --\n");
    }
    return 0;
}
