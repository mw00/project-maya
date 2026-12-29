// include/maya/kernels/cpu/iq1v_rows.hpp - AVX-512 VNNI fused gate/up and down rows for IQ1_S, IQ1_M, and IQ2_XXS
// (iq1v_rows.cpp): bit-for-bit identical to ggml-cpu's vec_dot, compiled in its own TU under /arch:AVX512 on MSVC
// (like iq2v_rows_z.cpp) and with per-function target attributes on GCC/Clang.  The caller (src/ds4/ds4_iq_cpu.cpp)
// checks CPUID features and verifies exact parity against ggml-cpu before dispatching here.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels::cpu::iq1v {

/// True when this build compiled the AVX-512 VNNI (F/BW/VL/DQ/VNNI + BMI2) IQ1_S / IQ1_M kernels.
bool vnni_ok();
/// True when this build compiled the AVX-512 VBMI+BITALG+VNNI IQ2_XXS kernels.
bool z512_ok();

/// Fused gate/up + SiLU (optional pre-SiLU clamp when limit > 0) for rows [r0, r1) and nt tokens.
/// fma_mode: bit 0 = FMA in block delta accumulation (IQ1_S), bit 1 = FMA in final delta combine (IQ1_S / IQ1_M).
void iq1s_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                  float* const* ff, int r0, int r1, float limit, int fma_mode);
void iq1s_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
               int fma_mode);

void iq1m_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                  float* const* ff, int r0, int r1, float limit, bool fma_final);
void iq1m_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1,
               bool fma_final);

void iq2xxs_gate_up(const uint8_t* gate, const uint8_t* up, size_t rb, int n, const void* const* act, int nt,
                    float* const* ff, int r0, int r1, float limit);
void iq2xxs_down(const uint8_t* w, size_t rb, int n, const void* const* act, int nt, float* const* out, int r0, int r1);

}  // namespace maya::kernels::cpu::iq1v
