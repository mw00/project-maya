// sycl/include/maya/sycl_kda_chunk.hpp - the KDA recurrence a chunk of tokens at a time (sycl/native/kda_chunk.cpp):
// the recurrence of glm_batch's kda_rec_split, after the twin's own preparation kernel.
#pragma once
#include <cstdint>

namespace maya::gpuport {
// The preparation has normalised the keys and queries and made the decays in place: q and k are then [T][n_head * 128]
// as read here, dec the same (the twin's g1_raw), beta_raw [T][n_head], the state [n_head][128][128] (a key dim a
// row, a value column a column), v [T][n_head * 128]: the values in, the raw outputs out.
// Both answer false when the kernel is not taken, and the caller's kernel is launched then.  The engine's door is
// kda_rec_chunked (MAYA_SYCL_KDA_CHUNK=0: off), which takes the kernel's own chunk size; kda_rec_chunked_forced is
// the same without the setting and names the chunk size (8 or 16), for the test.
bool kda_rec_chunked_forced(const float* qn, const float* kn, float* v, const float* dec, const float* beta_raw,
                            float* state, int n_head, int T, const void* stream, int chunk);
bool kda_rec_chunked(const float* qn, const float* kn, float* v, const float* dec, const float* beta_raw,
                     float* state, int n_head, int T, const void* stream);
}  // namespace maya::gpuport
