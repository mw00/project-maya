// include/strata/kernels/cpu/kq_avx512.hpp - AVX-512 VNNI multi-token dot products for Unsloth UD-Q4_K_XL's expert formats
// (Q4_K gate/up against Q8_K activations; Q5_1 down against Q8_1, Q8_0 down against Q8_0), bit-exact against the AVX2 contract's
// one-token dot for every token (the same rows kq_avx2.hpp gives).  See src/kernels/cpu/kq_avx512.cpp.
//
// The caller checks cpu_avx512_ok() (AVX-512 F / BW / VL / DQ / VNNI / VBMI) before it calls anything here: the translation unit is
// compiled for those, so on any other CPU the functions are an illegal instruction.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::kernels::cpu {

/// Q4_K (12), Q5_K (13), Q6_K (14), Q5_1 (7) and Q8_0 (8): the formats the AVX-512 rows cover.
/// `direct` (STRATA_RDNA23's CPU rows, native_expert.cpp passes rdna23_cpu_active()): the one- and two-token direct rows and the Q8_0 gate/up, Q4_K
/// down, Q5_K / Q6_K rows.  The wide-ISA file does not read the switch itself (#795).
bool kq512_supported(int ggml_type) noexcept;

/// ff[t][r] = silu(gate_r . a[t]) * (up_r . a[t]), rows [r0, r1); gate rows at blob, up rows at blob + up_off.  Q4_K / Q5_K / Q6_K / Q8_0; any `nt`.
void kq512_gu_rows(int ggml_type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1, bool direct = false);
/// out[t][r] = w_r . a[t], rows [r0, r1).  Q5_1 / Q8_0 / Q4_K / Q5_K / Q6_K; any `nt`.
void kq512_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1, bool direct = false);

/// Quantize `K` floats (multiple of 32) into 36-byte `block_q8_1` {fp32 d, int8 qs[32]} matching `i8_expert.cuh` bit-for-bit.
void i8_cpu_avx512_quantize(const float* x, void* dst_q8_1, int K);
/// True when the CPU runs this file's kernels (cpu_avx512_ok(): F/BW/VL/DQ/VNNI/VBMI) and both weight types are in {8=Q8_0, 12=Q4_K, 13=Q5_K, 14=Q6_K}.
/// Defined in native_expert.cpp (baseline ISA), so any CPU may ask.
bool i8_cpu_avx512_supported(int gu_type, int d_type) noexcept;
/// Full expert (gate/up -> SwiGLU -> i8 quant -> down) with `i8_expert.cuh`'s dot accumulation order.  NOT bit-exact against the GPU expert: the SwiGLU
/// takes the C library's expf where the GPU takes the device __expf (hardware exp on AMD), so a last-bit difference can change the q8_1 block scale.
void i8_cpu_avx512_expert(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob, size_t gu_row, size_t up_off,
                          size_t down_off, size_t d_row, const void* const* act_q8_1, int nt, float* const* out);
/// Wide 1-pass L1-tiled expert (arbitrary `nt >= 1`, 0-ULP bitwise identical to `i8_cpu_avx512_expert`).
void i8_cpu_avx512_expert_wide(int gu_type, int d_type, int n_embd, int n_ff, const uint8_t* blob, size_t gu_row, size_t up_off,
                               size_t down_off, size_t d_row, const uint8_t* const* act_ptrs, int nt, float* const* out_ptrs);

}  // namespace strata::kernels::cpu
