// Project Maya - qwen4moe
//
// Weight formats on the CPU: conversion between the GGUF block formats and FP32.
// Specification: llama.cpp PR #33626 (commit c1ba741d), MIT - ggml/src/ggml-quants.c and ggml/src/ggml-impl.h.
// The block layouts and the IQ lattice tables come from third_party/ggml/ggml-common.h (MIT, the format's
// definition); the conversion code is written for this engine.

#pragma once

#include <cstddef>
#include <cstdint>

namespace q4 {

// True when dequantize_row can read this ggml type.
bool quant_can_dequantize(uint32_t type);

// Converts n values (a whole number of blocks of `type`) from src, in the GGUF layout, to FP32.
// Throws q4::error for an unsupported type or a partial block.
void dequantize_row(uint32_t type, const void * src, float * dst, int64_t n);

// True when quantize_row can write this type (F32, F16, BF16 and Q8_0 at least: the KV-cache formats and tests).
// Also: F8_E4M3, Q4_0, Q4_1, Q5_0, Q5_1, Q1_0, Q2_0, MXFP4, NVFP4, TQ1_0, TQ2_0 (the reference quantizers, without an
// importance matrix). The K and IQ formats are decode-only.
bool quant_can_quantize(uint32_t type);

// Converts n FP32 values to `type`, rounding as the reference implementation does (byte-identical to ggml's
// quantize_row_*_ref for finite inputs). Throws q4::error.
void quantize_row(uint32_t type, const float * src, void * dst, int64_t n);

// Scalar conversions (round to nearest even where a rounding is involved), bit-identical to ggml's.
float    fp16_to_fp32(uint16_t h);  // a NaN keeps its payload and is made quiet
uint16_t fp32_to_fp16(float f);     // overflow (>= 65520) gives infinity; a NaN gives 0x7e00 with its sign
float    bf16_to_fp32(uint16_t h);
uint16_t fp32_to_bf16(float f);     // a NaN keeps its top payload bits and is made quiet
float    e4m3_to_fp32(uint8_t v);   // OCP FP8 E4M3 (no infinities, 0x7f / 0xff are NaN)
uint8_t  fp32_to_e4m3(float f);     // saturating: |f| >= 448 and infinities give +-448 (0x7e); a NaN gives 0x7f

// Dot product of one stored row (n values of `type`) with an FP32 vector: each run of 256 values is dequantised into
// a stack buffer and multiplied and summed in FP32 (eight lanes), and the runs are summed in double. It is exact up to
// that summation order, and deterministic. The reference engine's matmuls do not use it: they decode each row with
// dequantize_row and reduce with q4_ref.cpp's own dot() (eight float lanes summed pairwise, then a serial float tail).
// Neither is the GPU kernels' order: their canonical arithmetic is that of q4_canon.h (docs/qwen4moe/GPU_DESIGN.md
// 5.3: a dot is 16 FMA chains over fixed segments, then a fixed 16-lane tree; q4c_gemv_row decodes with
// dequantize_row and reduces that way), which the lane-parity tests and the CPU lane follow bit for bit. The
// reference is the tolerance baseline of the GPU tests, not a bitwise target.
float dot_row_f32(uint32_t type, const void * row, const float * x, int64_t n);

}  // namespace q4
