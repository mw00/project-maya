#pragma once

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace strata::nemochonk {

enum class NcQuantType : uint8_t {
    BF16      = 0,
    FP8_B32   = 1,
    F32       = 2,
    F16       = 3,
    Q8_0      = 4,   // 32 elems, 34 B
    Q3_K      = 5,   // 256 elems, 110 B
    Q4_K      = 6,   // 256 elems, 144 B
    Q5_K      = 7,   // 256 elems, 176 B
    Q6_K      = 8,   // 256 elems, 210 B
    MXFP4_OCP = 9,
    MXFP4_BLK = 10,  // GGUF type 39: 32 elems, 17 B
    S4_K      = 11,
    S3_K      = 12,
    S2_K      = 13,
    IQ2_XXS   = 14,  // 256 elems, 66 B
    IQ2_XS    = 15,  // 256 elems, 74 B
    IQ3_XXS   = 16,  // 256 elems, 98 B
    Q2_K      = 17,  // 256 elems, 84 B
    IQ1_S     = 18,  // 256 elems, 50 B
    IQ4_NL    = 19,  // 32 elems, 18 B
    IQ3_S     = 20,  // 256 elems, 110 B
    IQ2_S     = 21,  // 256 elems, 82 B
    IQ4_XS    = 22,  // 256 elems, 136 B
    IQ1_M     = 23,  // 256 elems, 56 B
    Q4_0      = 24,  // 32 elems, 18 B
    Q4_1      = 25,  // 32 elems, 20 B
    Q5_0      = 26,  // 32 elems, 22 B
    Q5_1      = 27,  // 32 elems, 24 B
    S8_K      = 28,
    S6_K      = 29,
    S2_E8P    = 30,
    UNKNOWN   = 255
};

inline bool nc_qtype_from_gguf(uint32_t gid, NcQuantType& out) noexcept {
    switch (gid) {
        case 0:  out = NcQuantType::F32;       return true;
        case 1:  out = NcQuantType::F16;       return true;
        case 2:  out = NcQuantType::Q4_0;      return true;
        case 3:  out = NcQuantType::Q4_1;      return true;
        case 6:  out = NcQuantType::Q5_0;      return true;
        case 7:  out = NcQuantType::Q5_1;      return true;
        case 8:  out = NcQuantType::Q8_0;      return true;
        case 10: out = NcQuantType::Q2_K;      return true;
        case 11: out = NcQuantType::Q3_K;      return true;
        case 12: out = NcQuantType::Q4_K;      return true;
        case 13: out = NcQuantType::Q5_K;      return true;
        case 14: out = NcQuantType::Q6_K;      return true;
        case 16: out = NcQuantType::IQ2_XXS;   return true;
        case 17: out = NcQuantType::IQ2_XS;    return true;
        case 18: out = NcQuantType::IQ3_XXS;   return true;
        case 19: out = NcQuantType::IQ1_S;     return true;
        case 20: out = NcQuantType::IQ4_NL;    return true;
        case 21: out = NcQuantType::IQ3_S;     return true;
        case 22: out = NcQuantType::IQ2_S;     return true;
        case 23: out = NcQuantType::IQ4_XS;    return true;
        case 29: out = NcQuantType::IQ1_M;     return true;
        case 30: out = NcQuantType::BF16;      return true;
        case 39: out = NcQuantType::MXFP4_BLK; return true;
        default: out = NcQuantType::UNKNOWN;   return false;
    }
}

inline int nc_device_sm_version(int dev_id) {
    int maj = 0, min = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev_id);
    cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev_id);
    return maj * 10 + min;
}

inline bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

inline bool nc_use_fp32_prefill(int dev_id) {
    return nc_device_sm_version(dev_id) < 70;  // Volta+ has fp16 tensor cores: f16 cuBLAS TC path beats fp32 dequant GEMM
}

inline void nc_check_cublas(cublasStatus_t st, const char* where) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "[nc] FATAL cuBLAS error %d in %s\n", (int)st, where);
        std::fflush(stderr);
        std::abort();
    }
}

inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}

inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;
    union {
        uint8_t*   raw    = nullptr;
        uint8_t*   fp8;
    };
    uint8_t*       e8m0   = nullptr;
    int            N       = 0;
    int            K       = 0;
    bool           is_fp8  = false;
    bool           fwht128 = false;
};

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;
};

void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_fp8(NcQuantType qt, const uint8_t* src, __nv_fp8_e4m3* dst,
                       int64_t total_elems, cudaStream_t stream);

bool nc_kquant_linear_f16a(cublasHandle_t handle, const __half* A, const NcLinearWeight& W, float* C, int M,
                           __half* w_scratch, size_t scratch_elems, cudaStream_t stream);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems = 0);

}  // namespace strata::nemochonk
