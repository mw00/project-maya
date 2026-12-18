// src/ds4/ds4_fitq_stub.cpp - Non-CUDA (HIP / SYCL) link stubs for FITQ 1.0 GPU entry points.
//
// FITQ 1.0 device kernels use NVIDIA CUDA IMMA instructions (sm_80+) and live in ds4_fitq.cu,
// which is compiled only on CUDA builds. On HIP and SYCL builds, ds4_model.cu rejects FITQ packs
// at load time with a clear message, and these stubs satisfy the linker without pulling CUDA PTX
// or CUDA-only APIs into non-CUDA toolchains.
#include "ds4_fitq.cuh"

namespace maya::ds4::fitq {

bool prepare(cudaStream_t) { return false; }
void shutdown_device() {}
bool mv(const x3::MvJob*, int, cudaStream_t) { return false; }
bool gemm_f32(const x3::Mat&, const float*, int, int, float*, int, float, cudaStream_t) { return false; }
bool gemm_f16(const x3::Mat&, const uint16_t*, int, int, float*, int, float, cudaStream_t) { return false; }
void rows(const x3::Mat&, uint16_t*, bool, cudaStream_t) {}
x3::Mat view(const x3::Mat& m, int, int, FitqMatDesc&) { return m; }
void moe_gate_up(const MoeArgs&, const float*, float*, cudaStream_t) {}
void moe_down(const MoeArgs&, const float*, const float*, float*, cudaStream_t) {}
bool win_experts(const WinArgs&, cudaStream_t) { return false; }
void set_prepare_x(const FitqExpertLayout&, const float*, int, int, int, cudaStream_t) {}
void set_gate_up(const SetArgs&, const float*, int, const int*, uint16_t*, int, cudaStream_t) {}
void set_down(const SetArgs&, const uint16_t*, int, float*, int, cudaStream_t) {}
void engram_dequant_int8row(const uint8_t*, int, int, float*, cudaStream_t) {}
void engram_dequant_int8row_f16(const uint8_t*, int, int, uint16_t*, cudaStream_t) {}
void engram_dequant_packedrow_t4(const uint8_t*, int, int, float, float*, cudaStream_t) {}
void engram_dequant_packedrow_t4_f16(const uint8_t*, int, int, float, uint16_t*, cudaStream_t) {}
int launch_errors() { return 0; }

}  // namespace maya::ds4::fitq
