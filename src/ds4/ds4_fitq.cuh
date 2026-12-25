// src/ds4/ds4_fitq.cuh - FITQ 1.0 GPU kernels for maya-ds4 (DeepSeek-V4.1-Flash).
//
// Drop-in device backend alongside EXL3 (exl3.hpp) and GGUF (ds4_gguf.cuh):
//   - x3::Mat with fmt == fitq::kFmtFITQ (raw -> host-owned FitqMatDesc*)
//   - x3::ExpertLayout with fmt == fitq::kFmtFITQ (uses FitqExpertLayout attached to Layer)
//   - INT8 Tensor Core IMMA (mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32) on sm_80+ (Ampere/Ada/Hopper/Blackwell),
//     with portable __dp4a fallback on older CUDA architectures.
//   - Covers dense mv (decode/verify T=1..16), batched INT8 IMMA gemm (prefill), FP16/BF16 row reconstruction,
//     routed MoE (moe_gate_up, moe_down, win_experts, set_gate_up, set_down), and FITQ Engram dequant (int8row / packedrow).
#pragma once

#include "ds4_fitq_format.hpp"
#include "maya/kernels/exl3.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace maya::ds4::fitq {

namespace x3 = maya::kernels::exl3;

/// Per-stream scratch initialization on the current CUDA device (call once per stream before graph capture).
bool prepare(cudaStream_t s);

/// Free all cached per-stream scratch on the current device (optional cleanup).
void shutdown_device();

/// Dense / verify-window FITQ matrix-vector & small-batch products (T = 1..16, x3::MvJob contract).
/// Each job's m->fmt must be kFmtFITQ and m->raw must point to a valid FitqMatDesc.
bool mv(const x3::MvJob* jobs, int n, cudaStream_t s);

/// Batched FITQ prefill GEMM using native INT8 Tensor Core IMMA (no intermediate FP16 weight reconstruction):
///   Y[r, 0..N-1] = beta * Y[r, 0..N-1] + (X[r] * W^T) for r < rows.
/// Supports both F32 input rows (xf) and FP16 input rows (x16).
bool gemm_f32(const x3::Mat& m, const float* xf, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s);
bool gemm_f16(const x3::Mat& m, const uint16_t* x16, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s);

/// Exact FP16/BF16 row reconstruction of a FITQ matrix: dst[r][c] = W[r][c] (N rows of K values).
/// Useful for cached attention weights or testing against cuBLAS.
void rows(const x3::Mat& m, uint16_t* dst, bool bf16, cudaStream_t s);

/// Create a column-output slice [c0, c0 + nc) of a FITQ matrix (c0, nc multiples of max(16, rot_out)).
/// Writes into caller-owned out_desc and returns an x3::Mat pointing to &out_desc.
x3::Mat view(const x3::Mat& m, int c0, int nc, FitqMatDesc& out_desc);

/// Routed MoE arguments for FITQ experts (mirrors x3::MoeArgs / WinArgs / SetArgs with FitqExpertLayout).
struct MoeArgs {
    const unsigned long long* plan_ptr = nullptr;   // [k] device pointers to expert blobs (0 = CPU lane)
    const float*              plan_w   = nullptr;   // [k] routing weights
    const float*              cpu_part = nullptr;   // [D] CPU lane output (or null)
    const int*                cpu_flag = nullptr;   // device flag (non-zero when cpu_part active)
    FitqExpertLayout          lay;
    int                       k      = 6;
    int                       n_embd = 5120;
    int                       n_ff   = 2304;
    float                     limit  = 10.0f;
};

void moe_gate_up(const MoeArgs& a, const float* x, float* h, cudaStream_t s);
void moe_down(const MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s);

struct WinArgs {
    const unsigned long long* grp_ptr   = nullptr;  // [max_groups] unique VRAM blob ptrs
    const int*                grp_start = nullptr;  // [max_groups + 1]
    const int*                grp_ent   = nullptr;  // [T * 8] entries = t * 8 + i
    const int*                n_groups  = nullptr;  // [1] device count
    const unsigned long long* plan_ptr  = nullptr;  // [T][8]
    const float*              plan_w    = nullptr;  // [T][8]
    const float*              cpu_part  = nullptr;  // [T][cpu_stride]
    size_t                    cpu_stride = 0;
    const int*                cpu_flag  = nullptr;  // [T]
    const float*              x         = nullptr;  // [T][x_stride]
    size_t                    x_stride  = 0;
    float*                    h         = nullptr;  // [T * 8][n_ff] scratch
    float*                    part      = nullptr;  // [T * 8][n_embd] scratch
    const float*              sh_out    = nullptr;  // [T][n_embd] or null
    float*                    out       = nullptr;  // [T][out_stride]
    size_t                    out_stride = 0;
    FitqExpertLayout          lay;
    int                       T          = 0;
    int                       k          = 6;
    int                       n_embd     = 5120;
    int                       n_ff       = 2304;
    float                     limit      = 10.0f;
    const unsigned*           wait_ptr   = nullptr;
    unsigned                  wait_val   = 0;
    int                       max_groups = 0;
    bool                      do_experts = true;
    bool                      do_combine = true;
};

bool win_experts(const WinArgs& a, cudaStream_t s);

struct SetArgs {
    const uint8_t*   wbase   = nullptr;
    size_t           stride  = 0;
    FitqExpertLayout lay;
    int              n_exp   = 0;
    const int*       bounds  = nullptr;   // [n_exp + 1] sorted row offsets
    int              row0    = 0;
    int              nrows   = 0;        // optional exact row count in this set (0 = read bounds[n_exp] - row0)
    int              max_rows = 0;
    int              n_embd  = 5120;
    int              n_ff    = 2304;
    float            limit   = 10.0f;
    const int*       acc_tok    = nullptr; // optional fused weighted scatter-add into y[acc_tok[lr]]
    const float*     acc_w      = nullptr;
    bool             x_prepared = false;   // true if set_prepare_x() already rotated unique tokens into StreamScratch
};

void set_prepare_x(const FitqExpertLayout& lay, const float* x, int ldx, int n_tokens, int n_embd, cudaStream_t s);
void set_gate_up(const SetArgs& a, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh, cudaStream_t s);
void set_down(const SetArgs& a, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s);

/// Engram table GPU dequantization for FITQ int8row (bfmt=4: [hd u8 | 2B fp16 scale] per row)
/// and FITQ packedrow t4 (bfmt=5: [stride_words*4 B | 2B fp16 scale] per row).
void engram_dequant_int8row(const uint8_t* raw_rows, int nrows, int hd, float* out_f32, cudaStream_t s);
void engram_dequant_int8row_f16(const uint8_t* raw_rows, int nrows, int hd, uint16_t* out_f16, cudaStream_t s);
void engram_dequant_packedrow_t4(const uint8_t* raw_rows, int nrows, int hd, float unit, float* out_f32, cudaStream_t s);
void engram_dequant_packedrow_t4_f16(const uint8_t* raw_rows, int nrows, int hd, float unit, uint16_t* out_f16, cudaStream_t s);

/// Launch error counter (for diagnostics).
int launch_errors();

}  // namespace maya::ds4::fitq
