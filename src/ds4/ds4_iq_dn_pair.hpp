// src/ds4/ds4_iq_dn_pair.hpp - Pure-C++ dispatch policy for down_kernel's PAIR (RW=4) form.
// Shared between src/ds4/ds4_iq.cu and tests/ds4_iq_dn_pair_test.cpp (no CUDA/HIP dependency).
#pragma once

namespace maya::ds4::gguf::iq {

// Opt-in parser for MAYA_IQ_DN_PAIR: off when unset, empty, or starting with '0'; on otherwise.
inline bool parse_dn_pair_env(const char* env) {
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

// Compile-time type/NE eligibility for down_kernel PAIR (RW=4, LPR=8):
// IQ3_XXS NE=2..8 and IQ3_S NE=8 (IQ3_XXS NE=1 loses on small G wave granularity; IQ3_S NE=4..6 spills registers).
constexpr bool dn_pair_type_ok(int type, int ne, int iq3_xxs, int iq3_s) {
    return (type == iq3_xxs && ne > 1 && ne <= 8) || (type == iq3_s && ne == 8);
}

// Runtime shape guard: PAIR eliminates RW=2's 8-lane tail idle cycle only when n_ff's 32-value sub-blocks
// do not divide 16 evenly (e.g. DeepSeek-V4.1-Flash n_ff=2304 -> 72 = 4.5 * 16; Hy4 n_ff=1536 -> 48 = 3 * 16 skips).
constexpr bool dn_pair_shape_ok(unsigned grid_x, int n_ff) {
    return (grid_x % 2u) == 0u && n_ff >= 512 && (n_ff % 32) == 0 && (n_ff / 32) >= 16 && ((n_ff / 32) % 16) != 0;
}

}   // namespace maya::ds4::gguf::iq
