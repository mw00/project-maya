// sycl/include/maya/sycl_mv_q6.hpp - the one-column Q6_K mat-vec read in coalesced loads (sycl/native/mv_q6.cpp),
// taken before glm_fast's mv runs its own kernel for those jobs.
#pragma once
#include <cstdint>

namespace maya::kernels::glmf {
struct MvJob;
}

namespace maya::gpuport {
// The jobs are mv's batch (maya/kernels/glm_fast.hpp): mv_q6_forced takes those that are not done yet, of type Q6_K,
// with one column and q8_1 activations, whose n_in is a multiple of 256, marks them in done, and answers whether it
// launched; a job it leaves keeps its done and the twin's kernel runs it.  skip is the calling thread's set_skip flag
// (non-zero there: the kernel does nothing, as the twin's do).  Both answer false when nothing was launched.
// mv_q6 is the engine's door: MAYA_SYCL_MV_Q6=0 keeps the twin's kernel.  mv_q6_forced is the same without the
// setting, for the test.
bool mv_q6_forced(const maya::kernels::glmf::MvJob* jobs, int n, bool* done, const int* skip, const void* stream);
bool mv_q6(const maya::kernels::glmf::MvJob* jobs, int n, bool* done, const int* skip, const void* stream);
}  // namespace maya::gpuport
