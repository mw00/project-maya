// Project Maya - qwen4moe
//
// Weight formats on the CPU: conversion between the GGUF block formats and FP32.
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
bool quant_can_quantize(uint32_t type);

// Converts n FP32 values to `type`, rounding as the reference implementation does. Throws q4::error.
void quantize_row(uint32_t type, const float * src, void * dst, int64_t n);

// Scalar conversions (round to nearest even where a rounding is involved).
float    fp16_to_fp32(uint16_t h);
uint16_t fp32_to_fp16(float f);
float    bf16_to_fp32(uint16_t h);
uint16_t fp32_to_bf16(float f);
float    e4m3_to_fp32(uint8_t v);  // OCP FP8 E4M3 (no infinities, 0x7f / 0xff are NaN)

// Dot product of one stored row (n values of `type`) with an FP32 vector, accumulated in FP32 after dequantising.
// The reference engine's matmuls are built on this; it is exact up to FP32 summation order.
float dot_row_f32(uint32_t type, const void * row, const float * x, int64_t n);

}  // namespace q4
