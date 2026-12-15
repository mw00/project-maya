// src/kernels/cuda/glm_v100_stub.cpp - no-op stubs when sm_70 is not built (RTX-only, CUDA 13+, HIP, SYCL).
#include "maya/kernels/glm_v100.hpp"

namespace maya::kernels::glm_v100 {

bool compiled() noexcept { return false; }
bool is_sm70_device(int) noexcept { return false; }
bool gemm_iq_f16_grouped_supported(int) noexcept { return false; }

bool gemm_iq_f16_grouped(int, const void*, size_t, int, int, const void*, int, const int32_t*, int, int, float*, int,
                         void*, int, const int32_t*) {
    return false;
}

bool mla_attn_wmma(const float*, const uint16_t*, const int*, const int*, int, int, int, float, int, float*, void*,
                   bool) {
    return false;
}

bool kda_rec_split(float*, float*, float*, float*, const float*, const float*, float, const float*, float*,
                   const float*, const float*, float, int, int, void*, void*) {
    return false;
}

bool bf16_to_f16(const uint16_t*, uint16_t*, int64_t, void*) { return false; }
bool pack_heads_f16(const float*, uint16_t*, int, int, int, void*) { return false; }
bool mv_q6_k(const glmf::MvJob*, int, const int*, void*) { return false; }
bool mvc_q6_k(const glmf::MvJob*, int, int, const int*, void*) { return false; }
bool kda_prep(const glmf::KdaPrepArgs&, void*) { return false; }
bool tp_ar_f32(const TpArDesc&, float*, void*) { return false; }
bool tp_ar_rows(const TpArRowsDesc&, float*, int, void*) { return false; }

}  // namespace maya::kernels::glm_v100
