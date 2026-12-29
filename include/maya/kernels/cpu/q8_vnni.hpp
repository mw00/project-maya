// include/maya/kernels/cpu/q8_vnni.hpp - bit-exact AVX-512VL+VNNI Q8_0 multi-token and 4-row CPU kernels.
#pragma once

#include <cstddef>
#include <cstdint>

namespace maya::kernels::cpu {

bool q8_vnni_ok() noexcept;

void q8_vnni_rows(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt,
                  float* const* out, int r0, int r1);

void q8_vnni_rows1(int type, const uint8_t* w, size_t rb, int n, const void* const* act, int nt,
                   float* const* out, int r0, int r1);

}  // namespace maya::kernels::cpu
