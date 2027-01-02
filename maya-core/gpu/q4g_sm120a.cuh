// SPDX-License-Identifier: Apache-2.0
// Project Maya - Maya-Core
// Spec: docs/maya-core/spec/gguf-quant-blocks.md
//
// Native Blackwell (sm_120a / sm_121a) block-scaled W4A8 (MXFP4 x MXFP8) and native mxf4nvf4
// (NVFP4 E2M1 x E2M1 with UE4M3 block scales) dense, grouped MoE, and fused Gate+Up+SwiGLU prefill kernels.
// Compiled in an isolated 120a-real/121a-real static library (q4_gpu_sm120a) so heterogeneous systems
// execute hardware block-scaled Tensor Cores on Blackwell GPUs while older architectures run existing
// portable CUDA kernels untouched.
#pragma once

#include "q4a_hy4.h"
#include "q4a_mm.h"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace q4g_sm120a {

struct dispatch_stats {
    uint64_t mxfp4_dense_64x16    = 0;
    uint64_t mxfp4_dense_128x64   = 0;
    uint64_t mxfp4_group_64x16    = 0;
    uint64_t mxfp4_group_128x64   = 0;
    uint64_t mxfp4_swiglu_unfused = 0;
    uint64_t mxfp4_swiglu_merged  = 0;
    uint64_t nvfp4_dense_64x16    = 0;
    uint64_t nvfp4_dense_128x64   = 0;
    uint64_t nvfp4_group_64x16    = 0;
    uint64_t nvfp4_group_128x64   = 0;
    uint64_t hy4_nvfp4_dense      = 0;
    uint64_t quant_mxfp8          = 0;
    uint64_t quant_nvfp4          = 0;
};

inline bool disabled_env() {
    const char * no = std::getenv("MAYA_Q4_NO_SM120A");
    return no != nullptr && (std::atoi(no) != 0 || std::strcmp(no, "on") == 0 || std::strcmp(no, "true") == 0);
}

bool binary_ready(int major, int minor);
dispatch_stats get_dispatch_stats();
void           reset_dispatch_stats();

// Linear row quantization (signature preserved for external forward-declared callers).
void launch_quant_f32_to_mxfp8(const float * x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                               uint8_t * out_fp8, uint8_t * out_sf, cudaStream_t st);

// Indexed/gather row quantization: compacts active rows x[cols[0..n_rows-1]] into out[0..n_rows-1].
// When tiles != nullptr && n_tiles > 0, only bucket entries covered by active tiles (< n_rows) are read.
void launch_quant_f32_to_mxfp8_indexed(const float * x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                                       const int32_t * cols, uint8_t * out_fp8, uint8_t * out_sf, cudaStream_t st,
                                       const int32_t * tiles = nullptr, int32_t n_tiles = 0);

void launch_dense_mxfp4_w4a8(const q4a_mm & a, const uint8_t * x_fp8, const uint8_t * x_sf, cudaStream_t st);

// Grouped W4A8 MXFP4 (both 5-arg legacy and 6-arg explicit x_rows overloads preserved).
void launch_grouped_mxfp4_w4a8(const q4a_mm & a, int32_t x_div, const uint8_t * x_fp8, const uint8_t * x_sf,
                               cudaStream_t st);
void launch_grouped_mxfp4_w4a8(const q4a_mm & a, int32_t x_div, int32_t x_rows, const uint8_t * x_fp8,
                               const uint8_t * x_sf, cudaStream_t st);

// Grouped W4A8 MXFP4 with explicit compact_x mode (reads compact rows c0+tid while scattering to cols[c0+tid]).
void launch_grouped_mxfp4_w4a8_ext(const q4a_mm & a, int32_t x_div, bool compact_x,
                                   const uint8_t * x_fp8, const uint8_t * x_sf, cudaStream_t st,
                                   int32_t x_rows = 0);

void launch_grouped_mxfp4_w4a8_swiglu(const q4a_mm & a_g, const q4a_mm & a_u, int32_t x_div,
                                      const uint8_t * x_fp8, const uint8_t * x_sf, float clamp_limit,
                                      bool merged_gu, cudaStream_t st);

// Scratch byte requirement for NVFP4 quantized activations (packed E2M1 hi+lo + UE4M3 scales + per-row FP32 scale).
inline uint64_t nvfp4_act_bytes(int32_t n_rows, int32_t n_in, bool hilo = true) {
    const uint64_t fp4_b = (((uint64_t) n_rows * (uint64_t) (hilo ? n_in : (n_in >> 1))) + 255ull) & ~255ull;
    const uint64_t sf_b  = (((uint64_t) n_rows * (uint64_t) (hilo ? (n_in >> 3) : (n_in >> 4))) + 255ull) & ~255ull;
    const uint64_t rsc_b = (((uint64_t) n_rows * sizeof(float)) + 255ull) & ~255ull;
    return fp4_b + sf_b + rsc_b;
}

void launch_quant_f32_to_nvfp4(const float * x, int32_t x_stride, int32_t n_rows, int32_t n_in,
                               uint8_t * scratch, bool hilo, cudaStream_t st,
                               const int32_t * cols = nullptr,
                               const int32_t * tiles = nullptr, int32_t n_tiles = 0);

void launch_dense_nvfp4_mxf4nvf4(const q4a_mm & a, const uint8_t * scratch, int32_t n_x_rows,
                                 bool hilo, cudaStream_t st);

void launch_grouped_nvfp4_mxf4nvf4(const q4a_mm & a, int32_t x_div, const uint8_t * scratch, int32_t n_x_rows,
                                   bool hilo, cudaStream_t st, bool compact_x = false);

// Native sm_120a mxf4nvf4 (E2M1 x E2M1 + UE4M3) kernel path for hy4 dense_nvfp4 (q4_hy4_nvfp4_mm).
void launch_quant_hy4_q8_to_nvfp4(const q4a_hy4 & a, uint8_t * scratch, bool hilo, cudaStream_t st);
void launch_hy4_dense_nvfp4_mxf4nvf4_gemm(const q4a_hy4 & a, const uint8_t * scratch, bool hilo, cudaStream_t st);
void launch_hy4_dense_nvfp4_mxf4nvf4(const q4a_hy4 & a, uint8_t * scratch, bool hilo, cudaStream_t st);

}  // namespace q4g_sm120a

// C-ABI entrypoint for fused sm_120a MXFP4 MoE-up + clamped ReLU^2 + 32-row MXFP8 requant (#2009).
extern "C" bool q4g_sm120a_mxfp4_moe_up_relu2_mxfp8(void * stream, const q4a_mm * a, int32_t x_div,
                                                    int32_t x_rows, const uint8_t * x_fp8,
                                                    const uint8_t * x_sf, uint8_t * out_fp8,
                                                    uint8_t * out_sf, float clamp_limit);
