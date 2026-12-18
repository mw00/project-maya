// include/maya/prefill/moe_rdna_f16.hpp - HIP-only RDNA3/4 FP16 WMMA grouped IQ prefill for GLM.
#pragma once

#include "maya/prefill/moe_fused_rdna4.hpp"

#include <cstddef>
#include <cstdint>

namespace maya::prefill::rdna_f16 {

#if defined(MAYA_USE_HIP)

bool available();
bool supported(int gu_type, int down_type);

// FP16 activation input x16 [T, n_embd] (indexed by src[r]), FP16 intermediate h16 [nrows, n_ff], FP32 output out [nrows, n_embd].
// Geometry matches maya::prefill::rdna4::Geometry (supports contiguous stride or non-contiguous offs[]).
void experts(const uint8_t* wbase, size_t stride, const maya::prefill::rdna4::Geometry& geo,
             int n_expert, const int* bounds, const int* host_bounds, void* tiles,
             const uint16_t* x16, const int* src, uint16_t* h16, float* out, void* stream);

#else

inline bool available() { return false; }
inline bool supported(int, int) { return false; }
inline void experts(const uint8_t*, size_t, const maya::prefill::rdna4::Geometry&,
                    int, const int*, const int*, void*,
                    const uint16_t*, const int*, uint16_t*, float*, void*) {}

#endif

}  // namespace maya::prefill::rdna_f16
