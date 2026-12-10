// src/nb43/nb43_blackwell.cuh - Blackwell (sm_120a) optimized GEMV, aligned Q6_K, MMA, and Tensor Core GEMM kernels.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace maya::nb43::bw {

// 16-byte aligned Q6_K super-block (224 bytes vs raw 210 bytes: +6.7% VRAM, lossless bit-exact weights).
// Eliminates unaligned 2-byte get_int_b2 loads and enables 128-bit/64-bit __ldcs streaming loads.
struct alignas(16) BlkQ6K_Fast {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t  scales[16];
    __half  d;
    uint8_t pad[14];
};
static_assert(sizeof(BlkQ6K_Fast) == 224, "BlkQ6K_Fast must be 224 bytes (16-byte aligned)");

// Extended type id for repacked 16-byte-aligned Q6_K blocks inside maya-nb43.
constexpr int kTypeQ6K_Fast = 114;

// Repack raw ggml Q6_K blocks [n_blocks] -> 16-byte-aligned BlkQ6K_Fast [n_blocks] on device.
void launch_repack_q6k(const void* raw_q6k, BlkQ6K_Fast* fast_q6k, int64_t n_blocks, cudaStream_t s);

// Fast B=1 streaming GEMV with coalesced weight loads.
// Supports up to 3 jobs sharing the same activation vector xq (e.g. Q+K+V or Gate+Up).
// Returns true if handled; false falls back to glmf::mv.
struct BwJob {
    const void* w = nullptr;
    float* y = nullptr;
    int type = 0;      // 12 (Q4_K), 13 (Q5_K), 30 (BF16), kTypeQ6K_Fast (114)
    int n_in = 0;
    int n_out = 0;
};

bool launch_gemv_b1(const BwJob* jobs, int n_jobs, const void* xq, cudaStream_t s);

// Balanced-warp sm_80+/sm_120a Tensor Core MMA for B = 5..8 columns
// (Q4_K, Q5_K, Q6_K_Fast using xq; raw BF16 using xf).
// Returns true if handled; false falls back to glmf::mv.
bool launch_mma_bn(const BwJob* jobs, int n_jobs, const void* xq, int64_t xq_cstride,
                   const float* xf, int B, cudaStream_t s);

// Fast coalesced dequantization of BlkQ6K_Fast -> FP16 for prefill.
void launch_dequant_q6k_fast_f16(const BlkQ6K_Fast* w, int64_t n_blocks, __half* dst, cudaStream_t s);

// Native sm_80+/sm_120a Tensor Core FP16->FP32 GEMM: Y_f32[T, N] = X_f16[T, K] @ W_f16[N, K]^T.
// Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 + 3-stage cp.async + ldmatrix.
bool launch_gemm_f16_f32(const __half* W_nk, const __half* X_tk, float* Y_tn, int T, int N, int K, cudaStream_t s);

// Native sm_80+/sm_120a Tensor Core direct zero-dequant BF16->FP32 GEMM: Y_f32[T, N] = X_bf16[T, K] @ W_bf16[N, K]^T.
// Uses mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 + 3-stage cp.async + ldmatrix.
bool launch_gemm_bf16_f32(const uint16_t* W_nk, const uint16_t* X_tk, float* Y_tn, int T, int N, int K, cudaStream_t s);

// Native sm_80+/sm_120a Tensor Core Causal GQA FlashAttention-2 Prefill (head_dim=128, G=6, FP16 or Q8_0 KV).
// 1 block = 1 KV head x 16 query tokens x all 6 GQA query heads (96x KV tile reuse in shared memory!).
// Returns true if handled; false falls back to scalar gqa_prefill_attn_kernel.
bool launch_flash_attn_prefill(const float* Q, const void* kv_k, const void* kv_v, int kv_mode,
                               int T, int pos0, int n_head, int n_kv, float scale,
                               float* out, cudaStream_t s);

}  // namespace maya::nb43::bw
