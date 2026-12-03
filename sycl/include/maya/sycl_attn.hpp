// sycl/include/maya/sycl_attn.hpp - the prompt's attention over the token's selected cells on the matrix units
// (sycl/native/prompt_attn.cpp): mla_attn_kernel's sums for glm_batch's mla_attn.
#pragma once
#include <cstdint>

namespace maya::gpuport {
// q_abs [T][n_head][512] and ctx [T][n_head][512], cells [T][n_sel_max] (a negative cell: none), nsel [T]; lat: a
// cell's row as 512 halves, or with lat_q8 its INT8 record of 544 bytes (512 codes, then a scale a 32), as lat8_rec.
// Both answer false when the kernel is not taken, and the caller's F32 kernel is launched then.  The engine's door is
// prompt_attn_xmx (MAYA_SYCL_ATTN_XMX=0: off); prompt_attn_xmx_forced is the same without the setting, for the test.
bool prompt_attn_xmx_forced(const float* q_abs, const uint16_t* lat, const int* cells, const int* nsel, int n_sel_max,
                            int64_t T, int n_head, float scale, float* ctx, bool lat_q8, const void* stream);
bool prompt_attn_xmx(const float* q_abs, const uint16_t* lat, const int* cells, const int* nsel,
                     int n_sel_max, int64_t T, int n_head, float scale, float* ctx, bool lat_q8,
                     const void* stream);
}  // namespace maya::gpuport
