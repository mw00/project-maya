// src/nb43/nb43_kernels.cuh - Fused Blackwell (sm_120a) CUDA kernels for Nanbeige4.3-3B Looped Transformer.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace maya::nb43 {

constexpr int kMaxBlock = 8;        // max tokens per decode/verify step (DFlash2 block_size = 8)
constexpr int kMaxSplits = 32;      // max split-K partitions for FlashDecoding attention
constexpr int kHeadDim = 128;       // Nanbeige4.3-3B head_dim
constexpr int kAttnPartStride = kHeadDim + 2;  // [m, l, acc[128]]

enum class KvMode : int {
    F16 = 0,
    Q8_0 = 1,
};

// Device-resident per-step dynamic parameters updated via a single 64-byte H2D async copy before cudaGraphLaunch.
struct StepDyn {
    int pos0;              // position of token 0 in this batch
    int kv_len;            // total KV positions valid after writing this batch (pos0 + B)
    int splits;            // active split-K count (1..kMaxSplits)
    int per_split;         // KV positions per split
    int tokens[kMaxBlock]; // input token ids for rows 0..B-1
};

// Device-side token embedding lookup (supports Q6_K, Q8_0, Q4_K, Q5_K, BF16, F16, F32).
// If dyn != nullptr, reads token ids from dyn->tokens[0..B-1]; otherwise from tok_ids[0..B-1].
void launch_embed_lookup(const void* table, int type, int n_vocab, const int* tok_ids, const StepDyn* dyn,
                         int B, int E, float* out, cudaStream_t s);

// Fused: optional residual add (h += add) + optional DFlash2 tap copy into ring buffer + RMSNorm -> x (optional) + q8_1.
// If tap_stage != nullptr, stores h[b, :] to tap_stage[((pos0 + b) % tap_ring) * tap_K * E + tap_k * E].
void launch_resid_rms_q8_1(float* h, const float* add, const float* norm_w, float eps, int B, int E,
                           float* x_out, void* xq_out,
                           float* tap_stage, int tap_ring, int tap_K, int tap_k,
                           int pos0, const StepDyn* dyn, cudaStream_t s);

// Fused Loop 0 -> Loop 1 boundary:
//   h += add; h = rms_norm(h, loop_norm_w, eps); [optional tap]; x = rms_norm(h, next_attn_norm_w, eps); xq = q8_1(x).
void launch_interloop_norm_q8_1(float* h, const float* add, const float* loop_norm_w, const float* next_attn_norm_w,
                                float eps, int B, int E, float* x_out, void* xq_out,
                                float* tap_stage, int tap_ring, int tap_K, int tap_k,
                                int pos0, const StepDyn* dyn, cudaStream_t s);

// Fused LLAMA_ROPE_TYPE_NORM (adjacent pairs 2j, 2j+1) on Q and K + store K, V into logical layer's KV cache.
// For KvMode::F16: kv_k / kv_v are __half* of shape [max_ctx, n_kv * kHeadDim].
// For KvMode::Q8_0: kv_k / kv_v are block_q8_0* of shape [max_ctx, n_kv * (kHeadDim / 32)].
void launch_rope_norm_kv_store(float* Q, float* K, const float* V,
                               void* kv_k, void* kv_v, KvMode kv_mode,
                               int B, int n_head, int n_kv, float rope_theta,
                               int pos0, const StepDyn* dyn, cudaStream_t s);

// Split-K FlashDecoding causal GQA attention (supports B=1..8, FP16 or Q8_0 KV, CUDA Graph dynamic splits).
// part scratch size: kMaxSplits * n_head * B * kAttnPartStride floats.
void launch_gqa_decode_split(const float* Q, const void* kv_k, const void* kv_v, KvMode kv_mode,
                             int B, int n_head, int n_kv, float scale,
                             int pos0, int splits, int per_split, const StepDyn* dyn,
                             float* part, cudaStream_t s);

// Merge split-K partials -> optional FP32 out + fused q8_1 quantization for Wo.
void launch_gqa_decode_merge_q8_1(const float* part, int B, int n_head,
                                  int splits, const StepDyn* dyn,
                                  float* out_f32, void* out_q8_1, cudaStream_t s);

// Single-pass 16-warp fused causal GQA decode + q8_1 quantization (works for B=1..8, kv_len<=4096).
// Eliminates attn_part_ global traffic and the separate merge launch; bit-identical across B=1 and B=2..8.
void launch_gqa_decode_direct_q8_1(const float* Q, const void* kv_k, const void* kv_v, KvMode kv_mode,
                                   int B, int n_head, int n_kv, float scale, int pos0, const StepDyn* dyn,
                                   float* out_f32, void* out_q8_1, cudaStream_t s);

// Fused SwiGLU (silu(gate) * up) + q8_1 quantization (writes optional FP32 out only when needed).
void launch_swiglu_q8_1(const float* gate, const float* up, int B, int n_ff,
                        float* out_f32, void* out_q8_1, cudaStream_t s);

// Causal GQA prefill attention for chunk [pos0 .. pos0 + T - 1] reading full KV cache [0 .. pos0 + T - 1].
void launch_gqa_prefill_attn(const float* Q, const void* kv_k, const void* kv_v, KvMode kv_mode,
                             int T, int pos0, int n_head, int n_kv, float scale,
                             float* out_f32, cudaStream_t s);

// Fast parallel argmax over B rows of logits[B, V] -> out_ids[B] (device int array).
void launch_argmax_rows(const float* logits, int B, int V, int* out_ids, cudaStream_t s);

// Dequantize a ggml weight matrix W [n_out, n_in] to row-major FP16 [n_out, n_in] for cuBLAS Tensor Core prefill.
bool launch_dequant_to_f16(const void* w, int type, int n_in, int n_out, __half* dst, cudaStream_t s);

// Convert FP32 [rows, cols] -> FP16 / BF16 [rows, cols] and FP16 -> FP32 (for Tensor Core prefill).
void launch_f32_to_f16(const float* src, __half* dst, int64_t n, cudaStream_t s);
void launch_f32_to_bf16(const float* src, uint16_t* dst, int64_t n, cudaStream_t s);
void launch_f16_to_f32(const __half* src, float* dst, int64_t n, cudaStream_t s);

// Standalone helper: capture target hidden rows into DFlash2 staging during prefill chunks.
void launch_tap_copy_rows(const float* h, int T, int E, float* tap_stage, int tap_ring, int tap_K, int tap_k,
                          int pos0, cudaStream_t s);

// Standalone SwiGLU FP32 (for cuBLAS FP16 prefill path).
void launch_swiglu_f32(const float* gate, const float* up, float* out, int64_t n, cudaStream_t s);

// Fused SwiGLU -> FP16 / BF16 (eliminates separate f32_to_f16/bf16 pass during Tensor Core prefill).
void launch_swiglu_f16(const float* gate, const float* up, __half* out_f16, int64_t n, cudaStream_t s);
void launch_swiglu_bf16(const float* gate, const float* up, uint16_t* out_bf16, int64_t n, cudaStream_t s);

// Standalone residual add (h += add) for prefill path.
void launch_resid_add(float* h, const float* add, int64_t n, cudaStream_t s);

// Standalone RMSNorm FP32 (for prefill path).
void launch_rms_norm_f32(const float* h, const float* w, float eps, int B, int E, float* out, cudaStream_t s);

// Fused optional residual add (h += add) + RMSNorm -> FP16 / BF16 (for Tensor Core prefill path).
void launch_resid_rms_f16(float* h, const float* add, const float* w, float eps, int B, int E,
                          __half* out_f16, cudaStream_t s);
void launch_resid_rms_bf16(float* h, const float* add, const float* w, float eps, int B, int E,
                           uint16_t* out_bf16, cudaStream_t s);

}  // namespace maya::nb43
