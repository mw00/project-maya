// src/mgpu/probe_kernels.cu - the topology probe's kernels: mapped-host reads and writes, and the flag ping-pong of the doorbell's path.
// Compiled as CUDA, or as HIP through the shim (cmake/hip_backend.cmake marks every src/**/*.cu HIP).
#include "probe_kernels.hpp"

namespace maya::qwen::mgpu::detail {

__global__ void k_read_mapped(const float4* __restrict__ p, size_t n, float* sink) {
    float acc = 0.0f;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float4 v = p[i];
        acc += v.x + v.y + v.z + v.w;
    }
    if (acc == 12345.678f) sink[0] = acc;   // practically never; keeps the loads live
}

__global__ void k_write_mapped(float4* __restrict__ p, size_t n) {
    const float4 v = make_float4(1.0f, 2.0f, 3.0f, 4.0f);
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) p[i] = v;
}

__global__ void k_pingpong(volatile uint32_t* out_flag, volatile uint32_t* in_flag, uint32_t iters, int starter, uint32_t spin_limit, uint32_t* status) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (uint32_t k = 1; k <= iters; ++k) {
        if (starter) {
            *out_flag = k;
            __threadfence_system();
        }
        uint32_t spins = 0;
        while (*in_flag != k) {
            if (++spins > spin_limit) { status[0] = 1; return; }
        }
        if (!starter) {
            *out_flag = k;
            __threadfence_system();
        }
    }
    status[0] = 0;
}

bool launch_read_mapped(const void* ptr, size_t bytes, float* sink, int blocks, cudaStream_t s) {
    k_read_mapped<<<blocks, 256, 0, s>>>((const float4*) ptr, bytes / sizeof(float4), sink);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_write_mapped(void* ptr, size_t bytes, int blocks, cudaStream_t s) {
    k_write_mapped<<<blocks, 256, 0, s>>>((float4*) ptr, bytes / sizeof(float4));
    return cudaGetLastError() == cudaSuccess;
}

bool launch_pingpong(volatile uint32_t* out_flag, volatile uint32_t* in_flag, uint32_t iters, int starter, uint32_t spin_limit, uint32_t* status, cudaStream_t s) {
    k_pingpong<<<1, 1, 0, s>>>(out_flag, in_flag, iters, starter, spin_limit, status);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::mgpu::detail
