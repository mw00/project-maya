// include/maya/kernels/cpu/iq_avx1.hpp - the CPU expert lane's rows on a CPU with AVX but not AVX2 (Sandy / Ivy
// Bridge): IQ2_XXS (16), IQ3_XXS (18), IQ3_S (21), IQ2_S (22), IQ4_XS (23), Q4_K (12) and Q5_K (13) against Q8_K
// activations in 128-bit integer lanes, each row's blocks decoded once for up to four tokens (GLM-5.3-Flash Maya-L:
// gate / up IQ3_S, down IQ4_XS or Q5_K, its MTP block's experts gate / up Q4_K, down Q5_K; DeepSeek V4.1's lane takes
// them where they time faster than its own rows).
//
// ggml-cpu, built for such a CPU (GGML_NATIVE there: __AVX__ and F16C, no __AVX2__ / __FMA__), runs the __AVX__ dots
// of ggml-cpu/arch/x86/quants.c - one token at a time, every token decoding the row again.  These rows compute the
// same exact int32 lanes per block (lanes 0-3 from the first 16 values of each 32-value chunk, 4-7 from the last 16;
// the same maddubs / madd operands, so the same 16-bit sums) and take ggml's float steps in ggml's order: per block
// acc + (d_x d_y) x lanes as a multiply and an add (no FMA on these CPUs), hsum_float_8, and the K-quants' min term as
// ggml sums it per type (Q5_K: one float, Q4_K: four float lanes) added last.  So every result equals ggml-cpu's dot bit for bit - native_expert.cpp checks that once a
// type against the dot this build runs (rows_match_ggml) before the lane takes them, and keeps ggml's dot where not.
//
// iq_avx1.cpp is compiled with AVX: call iq128_rows only where cpu_avx1_ok() (expert_layout.hpp).
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels::cpu {

/// The types iq128_rows takes (inline here: asking runs no AVX code).
constexpr bool iq128_supported(int ggml_type) noexcept {
    // IQ2_XXS, IQ3_XXS, IQ3_S, IQ2_S, IQ4_XS, Q4_K, Q5_K
    return ggml_type == 16 || ggml_type == 18 || ggml_type == 21 || ggml_type == 22 || ggml_type == 23 ||
           ggml_type == 12 || ggml_type == 13;
}

/// The types the lane takes these rows for at one token too: all but Q4_K, whose row is no faster than ggml-cpu's
/// __AVX__ dot there (Ivy Bridge, one thread: 0.95x; from two tokens on 1.13-1.24x) - its decode is two ANDs and a
/// shift, so sharing it across tokens is all there is to gain.
constexpr bool iq128_rows1_supported(int ggml_type) noexcept { return iq128_supported(ggml_type) && ggml_type != 12; }

/// out[t][r] = w_r . act[t] for the rows [r0, r1) (row r at w + r * row_bytes, n values, n % 256 == 0) and nt >= 1
/// Q8_K activations: four tokens a pass, each pass reading the rows once.  Requires cpu_avx1_ok() and
/// iq128_supported(ggml_type).
void iq128_rows(int ggml_type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
                float* const* out, int r0, int r1);

/// Tests: the block scales through F16C (true, the default where the CPU has it) or without it (false, as on Sandy
/// Bridge) - the same values either way.
void iq128_set_f16c(bool on) noexcept;

}  // namespace maya::kernels::cpu
